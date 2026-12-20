//! `MapResidual2d`: a residual step over a feature map.

use alloc::format;

use burn::{
    config::Config,
    module::{
        Module,
        Param,
    },
    nn::Initializer,
    prelude::Tensor,
    tensor::Device,
};

use crate::{
    blocks::{
        activation::{
            BunsenActivation,
            BunsenActivationConfig,
        },
        conv::{
            NormAct,
            NormActConfig,
        },
        images::{
            attention::FrameSelfAttention,
            drop::drop_path::{
                DropPath,
                DropPathConfig,
            },
        },
        maps::{
            FrameAttentionRun,
            MapSeq2d,
            MapSeq2dConfig,
            MapSeq2dMeta,
        },
    },
    burner::module::ModuleInit,
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
    support::validators::{
        expect_probability,
        try_probability,
    },
};

/// [`MapResidual2d`] Meta: the residual's channels and geometry, which are its
/// path's.
///
/// Implemented by [`MapResidual2dConfig`] and [`MapResidual2d`].
pub trait MapResidual2dMeta {
    /// The path's meta.
    fn path_meta(&self) -> &dyn MapSeq2dMeta;

    /// The input channels the residual requires: its path's.
    fn in_channels(&self) -> Option<usize> {
        self.path_meta().in_channels()
    }

    /// The output channels for an input of `in_channels` channels.
    fn out_channels_for(
        &self,
        in_channels: usize,
    ) -> usize {
        self.path_meta().out_channels_for(in_channels)
    }

    /// The stride: its path's (a shortcut matches it).
    fn stride(&self) -> [usize; 2] {
        self.path_meta().stride()
    }

    /// Predicts the output resolution: its path's.
    ///
    /// # Errors
    ///
    /// As [`MapSeq2dMeta::try_output_resolution`].
    fn try_output_resolution(
        &self,
        input_resolution: [usize; 2],
    ) -> BunsenResult<[usize; 2]> {
        self.path_meta().try_output_resolution(input_resolution)
    }
}

/// What a [`MapResidual2d`]'s path adds to: its shortcut.
#[derive(Config, Debug)]
pub enum MapShortcut2dConfig {
    /// The input, after the pre-activation when there is one.
    Identity,

    /// The raw input, before the pre-activation.
    RawIdentity,

    /// A projection of the input, after the pre-activation when there is
    /// one: a sequence to the path's channels at the path's stride.
    Projection(MapSeq2dConfig),

    /// No shortcut: the residual is its path alone.
    PathOnly,
}

/// A [`MapResidual2d`]'s shortcut kind, without the projection's modules.
#[derive(Config, Debug, Copy, PartialEq, Eq)]
pub enum MapShortcutKind {
    /// The input, after the pre-activation when there is one.
    Identity,

    /// The raw input, before the pre-activation.
    RawIdentity,

    /// A projection of the input.
    Projection,

    /// No shortcut.
    PathOnly,
}

/// [`MapResidual2d`] Config: `act(shortcut(p) + drop_path(γ ⊙ path(p)))`,
/// where `p = pre(x)`.
///
/// Implements [`MapResidual2dMeta`].
#[derive(Config, Debug)]
pub struct MapResidual2dConfig {
    /// The path.
    pub path: MapSeq2dConfig,

    /// What the path adds to.
    #[config(default = "MapShortcut2dConfig::Identity")]
    pub shortcut: MapShortcut2dConfig,

    /// A norm and an activation over the input, read by the path and the
    /// shortcut; none when `None`. Its feature count is set to the path's
    /// input channels at init.
    #[config(default = "None")]
    pub pre: Option<NormActConfig>,

    /// The initial value of a per-channel layer scale `γ` over the path's
    /// output; none when `None`.
    #[config(default = "None")]
    pub layer_scale: Option<f64>,

    /// The probability the path is dropped (stochastic depth, training
    /// only); above 0 only with a shortcut, which the dropped path leaves.
    #[config(default = 0.0)]
    pub drop_path_prob: f64,

    /// The activation after the add.
    #[config(default = "None")]
    pub act: Option<BunsenActivationConfig>,
}

impl MapResidual2dMeta for MapResidual2dConfig {
    fn path_meta(&self) -> &dyn MapSeq2dMeta {
        &self.path
    }
}

impl MapResidual2dConfig {
    /// Checks the residual's shape: a valid path; a shortcut that keeps the
    /// path's channels and stride (an identity: a path that keeps the
    /// input's); fixed channels for a pre-activation, a layer scale or a
    /// projection; and a drop-path probability, above 0 only with a
    /// shortcut.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, naming the field.
    pub fn try_validate(&self) -> BunsenResult<()> {
        const OWNER: &str = "MapResidual2dConfig";
        self.path.try_validate().context("path")?;
        let in_channels = self.path.in_channels();
        let fixed = |field: &'static str| -> BunsenResult<usize> {
            in_channels.ok_or_else(|| {
                ConstraintError::custom(
                    OWNER,
                    field,
                    "needs the path to fix its input channels (a pool-only path does not)",
                )
                .into()
            })
        };
        if self.pre.is_some() {
            fixed("pre")?;
        }
        if self.layer_scale.is_some() {
            fixed("layer_scale")?;
        }
        let stride = self.path.stride();
        match &self.shortcut {
            MapShortcut2dConfig::Identity | MapShortcut2dConfig::RawIdentity => {
                let keeps_channels = in_channels.is_none_or(|c| self.path.out_channels_for(c) == c);
                if !keeps_channels || stride != [1, 1] {
                    return Err(ConstraintError::custom(
                        OWNER,
                        "shortcut",
                        format!(
                            "an identity shortcut needs a path that keeps the map's shape; this \
                             one maps {in_channels:?} channels to {:?} at stride {stride:?}",
                            in_channels.map(|c| self.path.out_channels_for(c)),
                        ),
                    )
                    .into());
                }
            }
            MapShortcut2dConfig::Projection(projection) => {
                let in_channels = fixed("shortcut")?;
                let short = (
                    projection.try_out_channels_at(OWNER, "shortcut".into(), in_channels)?,
                    projection.stride(),
                );
                let path = (self.path.out_channels_for(in_channels), stride);
                if path != short {
                    return Err(ConstraintError::new(
                        OWNER,
                        "shortcut",
                        Rule::Relation {
                            lhs: (
                                "the projection's (out, stride)".into(),
                                format!("({}, {:?})", short.0, short.1),
                            ),
                            op: "==",
                            rhs: ("the path's".into(), format!("({}, {:?})", path.0, path.1)),
                        },
                    )
                    .into());
                }
            }
            MapShortcut2dConfig::PathOnly => {}
        }
        try_probability(self.drop_path_prob).context("drop_path_prob")?;
        if self.drop_path_prob > 0.0 && matches!(self.shortcut, MapShortcut2dConfig::PathOnly) {
            return Err(ConstraintError::custom(
                OWNER,
                "drop_path_prob",
                "a path-only residual has no shortcut to leave when its path drops",
            )
            .into());
        }
        Ok(())
    }
}

impl ModuleInit<MapResidual2d> for MapResidual2dConfig {
    /// Builds the residual.
    ///
    /// # Errors
    ///
    /// As [`try_validate`](MapResidual2dConfig::try_validate), and as the
    /// parts' `try_init`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<MapResidual2d> {
        self.try_validate()?;
        let in_channels = self.path.in_channels().unwrap_or_default();
        let out_channels = self.path.out_channels_for(in_channels);
        let (shortcut_kind, shortcut) = match &self.shortcut {
            MapShortcut2dConfig::Identity => (MapShortcutKind::Identity, None),
            MapShortcut2dConfig::RawIdentity => (MapShortcutKind::RawIdentity, None),
            MapShortcut2dConfig::Projection(projection) => (
                MapShortcutKind::Projection,
                Some(projection.try_init(device)?),
            ),
            MapShortcut2dConfig::PathOnly => (MapShortcutKind::PathOnly, None),
        };
        Ok(MapResidual2d {
            pre: self
                .pre
                .as_ref()
                .map(|pre| pre.try_init(in_channels, device))
                .transpose()
                .context("pre")?,
            path: self.path.try_init(device)?,
            shortcut,
            shortcut_kind,
            scale: self
                .layer_scale
                .map(|value| Initializer::Constant { value }.init([out_channels], device)),
            drop_path: drop_path_layer(self.drop_path_prob, device)?,
            act: self.act.as_ref().map(|a| a.try_init(device)).transpose()?,
        })
    }
}

/// A [`DropPath`] for a nonzero probability; none for 0.
fn drop_path_layer(
    drop_path_prob: f64,
    device: &Device,
) -> BunsenResult<Option<DropPath>> {
    (drop_path_prob != 0.0)
        .then(|| {
            DropPathConfig::new()
                .with_drop_prob(drop_path_prob)
                .try_init(device)
        })
        .transpose()
}

/// A residual step over a feature map:
/// `act(shortcut(p) + drop_path(γ ⊙ path(p)))`, where `p = pre(x)`.
///
/// The shortcut is the input after the pre-activation, the raw input, a
/// projection of the input after the pre-activation, or none (the step is its
/// path alone, and no drop path applies). Every part but the path is
/// optional.
///
/// Built by [`MapResidual2dConfig`].
/// Implements [`MapResidual2dMeta`].
///
/// ## Discussion
///
/// - A post-activation residual unit (`ResNet`'s basic and bottleneck blocks)
///   is a path of conv steps, an identity or projection shortcut, and an
///   activation after the add.
/// - A pre-activation unit (`ResNetV2`'s) has a `pre`; its projection reads the
///   pre-activated input, and its identity the raw one.
/// - A `ConvNeXt` block is a path of a depthwise conv with a channel layer norm
///   and two `1x1` convs, a layer scale, and an identity shortcut.
#[derive(Module, Debug)]
pub struct MapResidual2d {
    /// The pre-activation over the input.
    pub pre: Option<NormAct>,

    /// The path.
    pub path: MapSeq2d,

    /// The projection, when the shortcut is one.
    pub shortcut: Option<MapSeq2d>,

    /// The shortcut's kind.
    #[module(skip)]
    pub shortcut_kind: MapShortcutKind,

    /// The per-channel layer scale `γ`, `[out_channels]`.
    pub scale: Option<Param<Tensor<1>>>,

    /// Stochastic depth over the path.
    pub drop_path: Option<DropPath>,

    /// The activation after the add.
    pub act: Option<BunsenActivation>,
}

impl MapResidual2dMeta for MapResidual2d {
    fn path_meta(&self) -> &dyn MapSeq2dMeta {
        &self.path
    }
}

impl MapResidual2d {
    /// Applies the residual.
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, in_channels, height, width]`.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, out_height, out_width]`, as the path's.
    pub fn forward(
        &self,
        input: Tensor<4>,
    ) -> Tensor<4> {
        self.forward_with_frame_attention(input, &mut FrameSelfAttention::forward)
    }

    /// Applies the residual, each frame attention in its path run by
    /// `attend` ([`MapSeq2d::forward_with_frame_attention`]).
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, in_channels, height, width]`.
    /// - `attend`: runs each frame attention on its input.
    ///
    /// # Returns
    ///
    /// As [`Self::forward`].
    pub fn forward_with_frame_attention(
        &self,
        input: Tensor<4>,
        attend: &mut FrameAttentionRun<'_>,
    ) -> Tensor<4> {
        let raw = (self.pre.is_some() && self.shortcut_kind == MapShortcutKind::RawIdentity)
            .then(|| input.clone());
        let x = match &self.pre {
            Some(pre) => pre.forward(input),
            None => input,
        };
        let shortcut = match (self.shortcut_kind, &self.shortcut) {
            (MapShortcutKind::PathOnly, _) => None,
            (MapShortcutKind::Projection, Some(projection)) => Some(projection.forward(x.clone())),
            (MapShortcutKind::Projection, None) => {
                unreachable!("a projection shortcut holds its projection")
            }
            (MapShortcutKind::RawIdentity, _) => Some(raw.unwrap_or_else(|| x.clone())),
            (MapShortcutKind::Identity, _) => Some(x.clone()),
        };
        let r = self.path.forward_with_frame_attention(x, attend);
        let r = match &self.scale {
            Some(scale) => {
                let [width] = scale.dims();
                let dtype = r.dtype();
                r * scale.val().cast(dtype).reshape([1, width, 1, 1])
            }
            None => r,
        };
        let y = match shortcut {
            Some(shortcut) => {
                let r = match &self.drop_path {
                    Some(drop_path) => drop_path.forward(r),
                    None => r,
                };
                #[cfg(any(debug_assertions, test))]
                crate::contracts::assert_shape_contract_periodically!(
                    ["batch", "channels", "height", "width"],
                    &shortcut.dims(),
                    &[
                        ("batch", r.dims()[0]),
                        ("channels", r.dims()[1]),
                        ("height", r.dims()[2]),
                        ("width", r.dims()[3])
                    ]
                );
                r + shortcut
            }
            None => r,
        };
        match &self.act {
            Some(act) => act.forward(y),
            None => y,
        }
    }

    /// Whether the residual has a shortcut, which its path adds to: what a
    /// dropped path leaves.
    pub fn has_shortcut(&self) -> bool {
        self.shortcut_kind != MapShortcutKind::PathOnly
    }

    /// Sets the drop-path probability: a [`DropPath`] for a nonzero one, none
    /// for 0.
    ///
    /// # Panics
    ///
    /// If `drop_path_prob` is not a probability, or is above 0 on a residual
    /// without a shortcut ([`Self::has_shortcut`]).
    pub fn with_drop_path_prob(
        self,
        drop_path_prob: f64,
    ) -> Self {
        let drop_path_prob = expect_probability(drop_path_prob);
        assert!(
            drop_path_prob == 0.0 || self.has_shortcut(),
            "a drop path of probability {drop_path_prob} on a path-only residual, which has no \
             shortcut to leave"
        );
        let device = self.devices()[0].clone();
        Self {
            drop_path: drop_path_layer(drop_path_prob, &device)
                .unwrap_or_else(|e| panic!("a drop path of probability {drop_path_prob}: {e}")),
            ..self
        }
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        nn::{
            BatchNormConfig,
            PaddingConfig2d,
            conv::Conv2dConfig,
            pool::MaxPool2dConfig,
        },
        tensor::Distribution,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            conv::ConvBlock2dConfig,
            maps::{
                MapStep2d,
                MapStep2dConfig,
            },
            norm::BunsenNormalizationConfig,
        },
        errors::testing::{
            ErrorMatcher,
            text,
        },
        support::testing::{
            IDENTICAL,
            assert_tensors_close,
            cpu_device,
            seeded_tensor,
        },
    };

    /// A 3x3 conv block, padded to keep the size, with a batch norm and
    /// optionally a ReLU.
    fn conv(
        channels: [usize; 2],
        stride: usize,
        act: bool,
    ) -> ConvBlock2dConfig {
        ConvBlock2dConfig::new(
            Conv2dConfig::new(channels, [3, 3])
                .with_stride([stride, stride])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_bias(false),
        )
        .with_norm(Some(BatchNormConfig::new(0).into()))
        .with_act(act.then_some(BunsenActivationConfig::Relu))
        .match_norm_features()
    }

    /// A basic pair of conv blocks, the last without an activation.
    fn pair(
        channels: [usize; 2],
        stride: usize,
    ) -> MapSeq2dConfig {
        MapSeq2dConfig::convs(vec![
            conv(channels, stride, true),
            conv([channels[1]; 2], 1, false),
        ])
    }

    /// A strided `1x1` projection with a batch norm.
    fn projection(
        channels: [usize; 2],
        stride: usize,
    ) -> MapSeq2dConfig {
        MapSeq2dConfig::convs(vec![
            ConvBlock2dConfig::new(
                Conv2dConfig::new(channels, [1, 1])
                    .with_stride([stride, stride])
                    .with_bias(false),
            )
            .with_norm(Some(BatchNormConfig::new(0).into()))
            .with_act(None)
            .match_norm_features(),
        ])
    }

    fn input(channels: usize) -> Tensor<4> {
        seeded_tensor::<4>(
            17,
            [2, channels, 6, 7],
            Distribution::Default,
            &cpu_device(),
        )
    }

    fn relu(x: Tensor<4>) -> Tensor<4> {
        burn::tensor::activation::relu(x)
    }

    /// An identity residual with an activation after the add:
    /// `relu(x + path(x))`.
    #[test]
    #[serial]
    fn test_identity() {
        let r: MapResidual2d = MapResidual2dConfig::new(pair([4, 4], 1))
            .with_act(Some(BunsenActivationConfig::Relu))
            .init(&cpu_device());
        let x = input(4);
        let expected = relu(x.clone() + r.path.forward(x.clone()));
        r.forward(x)
            .into_data()
            .assert_eq(&expected.into_data(), true);
        assert_eq!(MapResidual2dMeta::in_channels(&r), Some(4));
        assert_eq!(MapResidual2dMeta::stride(&r), [1, 1]);
    }

    /// A projection shortcut changes the channels and the size with the path:
    /// `relu(proj(x) + path(x))`.
    #[test]
    #[serial]
    fn test_projection() {
        let config = MapResidual2dConfig::new(pair([4, 8], 2))
            .with_shortcut(MapShortcut2dConfig::Projection(projection([4, 8], 2)))
            .with_act(Some(BunsenActivationConfig::Relu));
        let r: MapResidual2d = config.init(&cpu_device());
        let x = input(4);
        let projection = r.shortcut.as_ref().expect("a projection");
        let expected = relu(projection.forward(x.clone()) + r.path.forward(x.clone()));
        let y = r.forward(x);
        assert_eq!(y.dims(), [2, 8, 3, 4]);
        assert_eq!(
            MapResidual2dMeta::try_output_resolution(&config, [6, 7]).unwrap(),
            [3, 4]
        );
        y.into_data().assert_eq(&expected.into_data(), true);
    }

    /// A pre-activation is read by the path and a projection; an identity
    /// reads it too, unless it is the raw identity.
    #[test]
    #[serial]
    fn test_pre_activation() {
        let device = cpu_device();
        let pre = NormActConfig::new(BatchNormConfig::new(0).into())
            .with_act(Some(BunsenActivationConfig::Relu));
        let x = input(4);

        let projected: MapResidual2d = MapResidual2dConfig::new(pair([4, 8], 2))
            .with_pre(Some(pre.clone()))
            .with_shortcut(MapShortcut2dConfig::Projection(projection([4, 8], 2)))
            .init(&device);
        let p = projected.pre.as_ref().unwrap().forward(x.clone());
        let expected =
            projected.shortcut.as_ref().unwrap().forward(p.clone()) + projected.path.forward(p);
        projected
            .forward(x.clone())
            .into_data()
            .assert_eq(&expected.into_data(), true);

        for (shortcut, raw) in [
            (MapShortcut2dConfig::Identity, false),
            (MapShortcut2dConfig::RawIdentity, true),
        ] {
            let r: MapResidual2d = MapResidual2dConfig::new(pair([4, 4], 1))
                .with_pre(Some(pre.clone()))
                .with_shortcut(shortcut)
                .init(&device);
            let p = r.pre.as_ref().unwrap().forward(x.clone());
            let short = if raw { x.clone() } else { p.clone() };
            let expected = short + r.path.forward(p);
            r.forward(x.clone())
                .into_data()
                .assert_eq(&expected.into_data(), true);
        }
    }

    /// With no shortcut the residual is its path, then its activation, in
    /// training too. (A drop path on it is refused: `test_refusals`.)
    #[test]
    #[serial]
    fn test_path_only() {
        let device = cpu_device().autodiff();
        let r: MapResidual2d = MapResidual2dConfig::new(pair([4, 8], 2))
            .with_shortcut(MapShortcut2dConfig::PathOnly)
            .with_act(Some(BunsenActivationConfig::Relu))
            .init(&device);
        let x = seeded_tensor::<4>(3, [2, 4, 6, 7], Distribution::Default, &device);
        let expected = relu(r.path.forward(x.clone()));
        r.forward(x)
            .into_data()
            .assert_eq(&expected.into_data(), true);
    }

    /// The layer scale multiplies the path's output per channel (axis 1),
    /// before the add, and starts at its initial value.
    #[test]
    #[serial]
    fn test_layer_scale() {
        let device = cpu_device();
        let mut r: MapResidual2d = MapResidual2dConfig::new(pair([4, 4], 1))
            .with_layer_scale(Some(1e-6))
            .init(&device);
        let scale = r.scale.as_ref().expect("a layer scale");
        assert_tensors_close(
            &scale.val(),
            &Tensor::<1>::full([4], 1e-6, &device),
            IDENTICAL,
        );
        let gamma = seeded_tensor::<1>(5, [4], Distribution::Default, &device);
        r.scale = Some(Param::from_tensor(gamma.clone()));
        let x = input(4);
        let expected = x.clone() + r.path.forward(x.clone()) * gamma.reshape([1, 4, 1, 1]);
        r.forward(x)
            .into_data()
            .assert_eq(&expected.into_data(), true);
    }

    /// A residual is a step: it nests in a sequence, and a sequence in it.
    #[test]
    #[serial]
    fn test_nests() {
        let device = cpu_device();
        let inner = MapSeq2dConfig::new(vec![
            MapStep2dConfig::MaxPool(
                MaxPool2dConfig::new([3, 3])
                    .with_strides([1, 1])
                    .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)),
            ),
            MapStep2dConfig::Residual(MapResidual2dConfig::new(pair([4, 4], 1))),
        ]);
        let seq: MapSeq2d = MapSeq2dConfig::new(vec![
            MapStep2dConfig::Residual(MapResidual2dConfig::new(inner)),
            MapStep2dConfig::Residual(
                MapResidual2dConfig::new(pair([4, 8], 2))
                    .with_shortcut(MapShortcut2dConfig::Projection(projection([4, 8], 2))),
            ),
        ])
        .init(&device);
        assert_eq!(seq.in_channels(), Some(4));
        assert_eq!(seq.out_channels(), Some(8));
        assert_eq!(seq.try_output_shape([2, 4, 6, 7]).unwrap(), [2, 8, 3, 4]);
        assert_eq!(seq.forward(input(4)).dims(), [2, 8, 3, 4]);
        let MapStep2d::Residual(outer) = &seq.steps[0] else {
            panic!("a residual step")
        };
        assert!(matches!(outer.path.steps[1], MapStep2d::Residual(_)));
    }

    /// Shortcuts that do not match the path, a pre-activation over a path
    /// with no fixed channels, and a drop-path probability out of range are
    /// refused.
    #[test]
    fn test_refusals() {
        let illegal = |config: MapResidual2dConfig| {
            ErrorMatcher::constraint().assert_err(&config.try_validate());
        };
        // An identity over a path that widens, or strides.
        illegal(MapResidual2dConfig::new(pair([4, 8], 1)));
        illegal(MapResidual2dConfig::new(pair([4, 4], 2)));
        // A projection of the wrong width, or stride.
        illegal(
            MapResidual2dConfig::new(pair([4, 8], 2))
                .with_shortcut(MapShortcut2dConfig::Projection(projection([4, 6], 2))),
        );
        illegal(
            MapResidual2dConfig::new(pair([4, 8], 2))
                .with_shortcut(MapShortcut2dConfig::Projection(projection([4, 8], 1))),
        );
        // A pre-activation, or a layer scale, over a pool-only path.
        let pools = MapSeq2dConfig::new(vec![MapStep2dConfig::MaxPool(
            MaxPool2dConfig::new([3, 3])
                .with_strides([1, 1])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)),
        )]);
        MapResidual2dConfig::new(pools.clone())
            .try_validate()
            .unwrap();
        illegal(
            MapResidual2dConfig::new(pools.clone()).with_pre(Some(NormActConfig::new(
                BunsenNormalizationConfig::Identity,
            ))),
        );
        illegal(MapResidual2dConfig::new(pools).with_layer_scale(Some(1.0)));
        illegal(MapResidual2dConfig::new(pair([4, 4], 1)).with_drop_path_prob(1.5));
        // A path the projection changes is fine with no shortcut, but then
        // has none to leave when it drops.
        MapResidual2dConfig::new(pair([4, 8], 2))
            .with_shortcut(MapShortcut2dConfig::PathOnly)
            .try_validate()
            .unwrap();
        ErrorMatcher::constraint()
            .display(text::contains("drop_path_prob"))
            .assert_err(
                &MapResidual2dConfig::new(pair([4, 8], 2))
                    .with_shortcut(MapShortcut2dConfig::PathOnly)
                    .with_drop_path_prob(0.1)
                    .try_validate(),
            );
    }

    /// A drop path on a path-only residual panics.
    #[test]
    #[should_panic(expected = "path-only residual")]
    fn test_drop_path_needs_a_shortcut() {
        let device = cpu_device();
        let residual = MapResidual2dConfig::new(pair([4, 8], 2))
            .with_shortcut(MapShortcut2dConfig::PathOnly)
            .init(&device);
        assert!(!residual.has_shortcut());
        let _ = residual.with_drop_path_prob(0.1);
    }
}
