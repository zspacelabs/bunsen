//! `PyramidMapHead`: one map from a feature pyramid.

use alloc::{
    format,
    string::String,
    vec::Vec,
};

use burn::{
    config::Config,
    module::Module,
    prelude::Tensor,
    tensor::{
        Device,
        module::interpolate,
        ops::{
            InterpolateMode,
            InterpolateOptions,
        },
    },
};

use crate::{
    blocks::{
        images::pyramid::{
            PyramidFusion,
            PyramidFusionConfig,
            PyramidFusionMeta,
            PyramidResample,
            PyramidResampleConfig,
            PyramidResampleMeta,
        },
        maps::{
            MapSeq2d,
            MapSeq2dConfig,
            MapSeq2dMeta,
        },
    },
    burner::module::ModuleInit,
    contracts::assert_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
};

/// [`PyramidMapHead`] Meta: the levels it reads and the map it returns,
/// read from its parts.
///
/// Implemented by [`PyramidMapHeadConfig`] and [`PyramidMapHead`].
pub trait PyramidMapHeadMeta {
    /// The input levels' channels, finest first.
    fn in_channels(&self) -> Vec<usize>;

    /// What the map predicts (`"prototypes"`): how a decoder finds it.
    fn name(&self) -> &str;

    /// The fusion of the levels before the merges; `None` without one.
    fn fusion_meta(&self) -> Option<&dyn PyramidFusionMeta>;

    /// The steps over the merged finest level.
    fn pre_meta(&self) -> &dyn MapSeq2dMeta;

    /// The upsample after `pre`; `None` without one.
    fn upsample_meta(&self) -> Option<&dyn PyramidResampleMeta>;

    /// The steps after the upsample; `None` without them.
    fn post_meta(&self) -> Option<&dyn MapSeq2dMeta>;

    /// The levels' channels after the fusion, finest first: the input
    /// levels' when there is none.
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal), with a
    /// [`ConstraintError`] cause: a fusion that does not take the input
    /// levels, or that does not validate
    /// ([`PyramidFusionMeta::try_out_channels`]).
    fn try_fused_channels(&self) -> BunsenResult<Vec<usize>> {
        let in_channels = self.in_channels();
        let Some(fusion) = self.fusion_meta() else {
            return Ok(in_channels);
        };
        let fusion_in = fusion.in_channels();
        if fusion_in != in_channels {
            return Err(ConstraintError::new(
                "PyramidMapHeadConfig",
                "fusion",
                Rule::Relation {
                    lhs: ("in_channels".into(), format!("{fusion_in:?}")),
                    op: "==",
                    rhs: ("the head's".into(), format!("{in_channels:?}")),
                },
            )
            .into());
        }
        fusion.try_out_channels().context("fusion")
    }

    /// The map's channels: the finest fused level's through `pre`, the
    /// upsample and `post`.
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal), with a
    /// [`ConstraintError`] cause: no levels, or as
    /// [`try_fused_channels`](Self::try_fused_channels).
    fn try_out_channels(&self) -> BunsenResult<usize> {
        let finest =
            self.try_fused_channels()?.first().copied().ok_or_else(|| {
                ConstraintError::zero_or_empty("PyramidMapHeadConfig", "in_channels")
            })?;
        let mut channels = self.pre_meta().out_channels_for(finest);
        if let Some(upsample) = self.upsample_meta() {
            channels = upsample.out_channels_for(channels);
        }
        Ok(match self.post_meta() {
            Some(post) => post.out_channels_for(channels),
            None => channels,
        })
    }

    /// The factor the map's resolution is the finest level's by, `[height,
    /// width]`: its upsample's, else `[1, 1]`.
    fn upsample_factor(&self) -> [usize; 2] {
        self.upsample_meta()
            .and_then(|u| u.upsample_factor())
            .unwrap_or([1, 1])
    }
}

/// [`PyramidMapHead`] Config.
///
/// Implements [`PyramidMapHeadMeta`].
#[derive(Config, Debug)]
pub struct PyramidMapHeadConfig {
    /// What the map predicts: how a decoder finds it.
    pub name: String,

    /// The input levels' channels, finest first.
    pub in_channels: Vec<usize>,

    /// A fusion of the levels before the merges (a feature pyramid network's
    /// laterals and top-down sum), on the input levels; the merges, and the
    /// steps, read its output levels. None when unset.
    #[config(default = "None")]
    pub fusion: Option<PyramidFusionConfig>,

    /// The merges of the coarser levels into the finest, from level 1 on:
    /// each a sequence to the finest level's channels at its own resolution,
    /// whose output is upsampled (nearest) to the finest level's size and
    /// added to it. Fewer than the coarser levels merge the first; none reads
    /// the finest level alone.
    pub merge: Vec<MapSeq2dConfig>,

    /// The steps over the merged finest level, at its resolution.
    pub pre: MapSeq2dConfig,

    /// An exact upsample after `pre` (a nearest one, an interpolation by
    /// whole factors, or a transposed conv whose kernel is its stride).
    #[config(default = "None")]
    pub upsample: Option<PyramidResampleConfig>,

    /// The steps after the upsample, at its resolution.
    #[config(default = "None")]
    pub post: Option<MapSeq2dConfig>,
}

impl PyramidMapHeadConfig {
    /// Validates the head: at least one level; a fusion, if any, on the
    /// input levels; no more merges than coarser levels; each merge, `pre`
    /// and `post` valid, keeping their input's resolution (stride 1) and
    /// taking the channels before them (the fusion's output levels'); each
    /// merge to the finest level's channels; the upsample exact, on `pre`'s
    /// channels.
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal), with a
    /// [`ConstraintError`] cause naming the part.
    pub fn try_validate(&self) -> BunsenResult<()> {
        const OWNER: &str = "PyramidMapHeadConfig";
        if self.in_channels.is_empty() {
            return Err(ConstraintError::zero_or_empty(OWNER, "in_channels").into());
        }
        let levels = self.try_fused_channels()?;
        let finest = levels[0];
        let coarser = levels.len() - 1;
        if self.merge.len() > coarser {
            return Err(ConstraintError::new(
                OWNER,
                "merge",
                Rule::Relation {
                    lhs: ("merges".into(), format!("{}", self.merge.len())),
                    op: "<=",
                    rhs: ("coarser levels".into(), format!("{coarser}")),
                },
            )
            .into());
        }
        for (i, merge) in self.merge.iter().enumerate() {
            let out = merge.try_resident_at(OWNER, format!("merge[{i}]").into(), levels[i + 1])?;
            if out != finest {
                return Err(ConstraintError::new(
                    OWNER,
                    format!("merge[{i}]"),
                    Rule::Relation {
                        lhs: ("out channels".into(), format!("{out}")),
                        op: "==",
                        rhs: ("the finest level's".into(), format!("{finest}")),
                    },
                )
                .into());
            }
        }
        let mut channels = self.pre.try_resident_at(OWNER, "pre".into(), finest)?;
        if let Some(upsample) = &self.upsample {
            if upsample.upsample_factor().is_none() {
                return Err(ConstraintError::custom(
                    OWNER,
                    "upsample",
                    "an exact upsample: a nearest one, an interpolation by whole factors, or a \
                     transposed conv whose kernel is its stride, unpadded and undilated",
                )
                .into());
            }
            if let Some(required) = upsample.in_channels()
                && required != channels
            {
                return Err(ConstraintError::new(
                    OWNER,
                    "upsample",
                    Rule::Relation {
                        lhs: ("pre's out channels".into(), format!("{channels}")),
                        op: "==",
                        rhs: ("in_channels".into(), format!("{required}")),
                    },
                )
                .into());
            }
            channels = upsample.out_channels_for(channels);
        }
        if let Some(post) = &self.post {
            post.try_resident_at(OWNER, "post".into(), channels)?;
        }
        Ok(())
    }
}

impl PyramidMapHeadMeta for PyramidMapHeadConfig {
    fn in_channels(&self) -> Vec<usize> {
        self.in_channels.clone()
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn fusion_meta(&self) -> Option<&dyn PyramidFusionMeta> {
        self.fusion.as_ref().map(|f| f as &dyn PyramidFusionMeta)
    }

    fn pre_meta(&self) -> &dyn MapSeq2dMeta {
        &self.pre
    }

    fn upsample_meta(&self) -> Option<&dyn PyramidResampleMeta> {
        self.upsample
            .as_ref()
            .map(|u| u as &dyn PyramidResampleMeta)
    }

    fn post_meta(&self) -> Option<&dyn MapSeq2dMeta> {
        self.post.as_ref().map(|p| p as &dyn MapSeq2dMeta)
    }
}

impl ModuleInit<PyramidMapHead> for PyramidMapHeadConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<PyramidMapHead> {
        self.try_validate()?;
        let merge = self
            .merge
            .iter()
            .enumerate()
            .map(|(i, m)| m.try_init(device).with_context(|| format!("merge[{i}]")))
            .collect::<BunsenResult<Vec<_>>>()?;
        Ok(PyramidMapHead {
            name: self.name.clone(),
            in_channels: self.in_channels.clone(),
            fusion: self
                .fusion
                .as_ref()
                .map(|f| f.try_init(device))
                .transpose()
                .context("fusion")?,
            merge,
            pre: self.pre.try_init(device).context("pre")?,
            upsample: self
                .upsample
                .as_ref()
                .map(|u| u.try_init(device))
                .transpose()
                .context("upsample")?,
            post: self
                .post
                .as_ref()
                .map(|p| p.try_init(device))
                .transpose()
                .context("post")?,
        })
    }
}

/// One map from a feature pyramid: an optional fusion of the levels, the
/// coarser levels merged into the finest (each through its own steps,
/// upsampled by nearest and added), then steps, an optional exact upsample,
/// and steps. An instance-segmenting detector's mask prototypes are one, at
/// twice the finest level's resolution; a depth head with a feature pyramid
/// network of its own, another.
///
/// Built by [`PyramidMapHeadConfig`].
/// Implements [`PyramidMapHeadMeta`].
#[derive(Module, Debug)]
pub struct PyramidMapHead {
    /// What the map predicts.
    #[module(skip)]
    pub name: String,

    /// The input levels' channels, finest first.
    #[module(skip)]
    pub in_channels: Vec<usize>,

    /// The levels' fusion before the merges.
    pub fusion: Option<PyramidFusion>,

    /// The coarser levels' merges, from level 1 on.
    pub merge: Vec<MapSeq2d>,

    /// The steps over the merged finest level.
    pub pre: MapSeq2d,

    /// The upsample.
    pub upsample: Option<PyramidResample>,

    /// The steps after the upsample.
    pub post: Option<MapSeq2d>,
}

impl PyramidMapHeadMeta for PyramidMapHead {
    fn in_channels(&self) -> Vec<usize> {
        self.in_channels.clone()
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn fusion_meta(&self) -> Option<&dyn PyramidFusionMeta> {
        self.fusion.as_ref().map(|f| f as &dyn PyramidFusionMeta)
    }

    fn pre_meta(&self) -> &dyn MapSeq2dMeta {
        &self.pre
    }

    fn upsample_meta(&self) -> Option<&dyn PyramidResampleMeta> {
        self.upsample
            .as_ref()
            .map(|u| u as &dyn PyramidResampleMeta)
    }

    fn post_meta(&self) -> Option<&dyn MapSeq2dMeta> {
        self.post.as_ref().map(|p| p as &dyn MapSeq2dMeta)
    }
}

impl PyramidMapHead {
    /// The finest level with the coarser levels merged in, after the
    /// fusion.
    ///
    /// # Arguments
    ///
    /// - `levels`: one `[batch, in_channels[l], height_l, width_l]` map per
    ///   level, finest first; each coarser one an integer fraction of the
    ///   finest's size.
    ///
    /// # Returns
    ///
    /// `[batch, channels, height_0, width_0]`: the finest level's channels,
    /// after the fusion.
    pub fn forward_merged(
        &self,
        levels: Vec<Tensor<4>>,
    ) -> Tensor<4> {
        assert_eq!(
            levels.len(),
            self.in_channels.len(),
            "the head takes {} levels",
            self.in_channels.len()
        );
        for (x, &channels) in levels.iter().zip(&self.in_channels) {
            assert_shape_contract!(
                ["batch", "channels", "height", "width"],
                &x.dims(),
                &[("channels", channels)]
            );
        }
        let levels = match &self.fusion {
            Some(fusion) => fusion.forward(levels),
            None => levels,
        };
        let mut levels = levels.into_iter();
        let mut merged = levels.next().expect("at least one level");
        let [_, _, height, width] = merged.dims();
        for (merge, level) in self.merge.iter().zip(levels) {
            // Half-pixel nearest (no corner alignment): at an integer ratio,
            // each coarse value repeated over its block.
            let up = interpolate(
                merge.forward(level),
                InterpolateOptions::new(InterpolateMode::Nearest)
                    .with_align_corners(false)
                    .with_output_size([height, width]),
            );
            merged = merged + up;
        }
        merged
    }

    /// The map.
    ///
    /// # Arguments
    ///
    /// - `levels`: as [`forward_merged`](Self::forward_merged)'s.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, height_0 · f_h, width_0 · f_w]`, `f` the
    /// [`upsample_factor`](PyramidMapHeadMeta::upsample_factor).
    pub fn forward(
        &self,
        levels: Vec<Tensor<4>>,
    ) -> Tensor<4> {
        let mut x = self.pre.forward(self.forward_merged(levels));
        if let Some(upsample) = &self.upsample {
            x = upsample.forward(x);
        }
        match &self.post {
            Some(post) => post.forward(x),
            None => x,
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::{
        string::ToString,
        vec,
    };

    use burn::{
        nn::{
            BatchNormConfig,
            PaddingConfig2d,
            conv::{
                Conv2dConfig,
                ConvTranspose2dConfig,
            },
            interpolate::{
                Interpolate2dConfig,
                InterpolateMode,
            },
        },
        tensor::Distribution,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            activation::BunsenActivationConfig,
            conv::ConvBlock2dConfig,
            images::pyramid::{
                PyramidDirection,
                PyramidMerge,
                PyramidPassConfig,
                PyramidStepConfig,
            },
            maps::{
                MapExpAffine2dConfig,
                MapStep2dConfig,
            },
        },
        errors::testing::ErrorMatcher,
        support::testing::{
            ROUNDING,
            assert_meta,
            assert_tensors_close,
            cpu_device,
            expect_variant,
            seeded_tensor,
        },
    };

    /// A conv block, `kernel` square, padded to keep the resolution, normed
    /// and `SiLU`-activated.
    fn conv(
        channels: [usize; 2],
        kernel: usize,
    ) -> MapSeq2dConfig {
        let pad = kernel / 2;
        MapSeq2dConfig::convs(vec![
            ConvBlock2dConfig::new(
                Conv2dConfig::new(channels, [kernel, kernel])
                    .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                    .with_bias(false),
            )
            .with_norm(Some(BatchNormConfig::new(0).into()))
            .with_act(Some(BunsenActivationConfig::Silu))
            .match_norm_features(),
        ])
    }

    /// Three levels (4, 6, 8 channels), both coarser ones merged, a `3x3` to
    /// 5, a transposed conv `2x2` stride 2 to 5, a `1x1` to 3.
    fn config() -> PyramidMapHeadConfig {
        PyramidMapHeadConfig::new(
            "prototypes".to_string(),
            vec![4, 6, 8],
            vec![conv([6, 4], 1), conv([8, 4], 1)],
            conv([4, 5], 3),
        )
        .with_upsample(Some(PyramidResampleConfig::Transposed(
            ConvTranspose2dConfig::new([5, 5], [2, 2]).with_stride([2, 2]),
        )))
        .with_post(Some(conv([5, 3], 1)))
    }

    #[test]
    fn test_meta() {
        let config = config();
        let head: PyramidMapHead = config.init(&cpu_device());
        assert_meta!([config, head] => {
            in_channels: vec![4, 6, 8],
            name: "prototypes",
            upsample_factor: [2, 2],
        });
        for meta in [&config as &dyn PyramidMapHeadMeta, &head] {
            assert_eq!(meta.try_fused_channels().unwrap(), vec![4, 6, 8]);
            assert_eq!(meta.try_out_channels().unwrap(), 3);
        }
        let plain = PyramidMapHeadConfig::new("map".to_string(), vec![4], vec![], conv([4, 7], 1));
        assert_eq!(plain.try_out_channels().unwrap(), 7);
        assert_eq!(plain.upsample_factor(), [1, 1]);
    }

    /// The forward is each coarser level through its merge, upsampled by
    /// nearest (each value repeated over its block) and added to the finest;
    /// then `pre`, the upsample and `post`, the map at twice the finest
    /// level's resolution.
    #[test]
    #[serial]
    fn test_forward_composes() {
        let device = cpu_device();
        let head: PyramidMapHead = config().init(&device);
        let levels = vec![
            seeded_tensor::<4>(1, [2, 4, 8, 12], Distribution::Default, &device),
            seeded_tensor::<4>(2, [2, 6, 4, 6], Distribution::Default, &device),
            seeded_tensor::<4>(3, [2, 8, 2, 3], Distribution::Default, &device),
        ];
        let repeat = |x: Tensor<4>, f: usize| {
            let [b, c, h, w] = x.dims();
            x.reshape([b, c, h, 1, w, 1])
                .expand([b, c, h, f, w, f])
                .reshape([b, c, h * f, w * f])
        };
        let merged = levels[0].clone()
            + repeat(head.merge[0].forward(levels[1].clone()), 2)
            + repeat(head.merge[1].forward(levels[2].clone()), 4);
        assert_tensors_close(&head.forward_merged(levels.clone()), &merged, ROUNDING);

        expect_variant!(
            let PyramidResample::Transposed(up) = head.upsample.as_ref().unwrap(),
            "a transposed conv",
        );
        let expected = head
            .post
            .as_ref()
            .unwrap()
            .forward(up.forward(head.pre.forward(merged)));
        let out = head.forward(levels);
        assert_eq!(out.dims(), [2, 3, 16, 24]);
        assert_tensors_close(&out, &expected, ROUNDING);
    }

    /// Three levels (4, 6, 8 channels) through a feature pyramid network of
    /// the head's own (`1x1` laterals to 5; a top-down pass that upsamples by
    /// a corner-aligned bilinear x2, adds, and refines by a `3x3`); then a
    /// `3x3` to 4, a transposed conv `2x2` stride 2, a `1x1` to 2 and an
    /// exponentiated affine.
    fn fused_config() -> PyramidMapHeadConfig {
        let step = || {
            PyramidStepConfig::new(
                PyramidResampleConfig::Interpolate(
                    Interpolate2dConfig::new()
                        .with_scale_factor(Some([2.0, 2.0]))
                        .with_mode(InterpolateMode::Linear)
                        .with_align_corners(true),
                ),
                conv([5, 5], 3),
            )
            .with_merge(PyramidMerge::Add)
        };
        let fusion = PyramidFusionConfig::new(
            vec![4, 6, 8],
            vec![PyramidPassConfig::new(
                PyramidDirection::TopDown,
                vec![step(), step()],
            )],
        )
        .with_laterals(vec![conv([4, 5], 1), conv([6, 5], 1), conv([8, 5], 1)]);
        let mut post = conv([4, 2], 1);
        post.steps.push(MapStep2dConfig::ExpAffine(
            MapExpAffine2dConfig::new(2).with_clamp(Some([-4.0, 5.0])),
        ));
        PyramidMapHeadConfig::new("depth".to_string(), vec![4, 6, 8], vec![], conv([5, 4], 3))
            .with_fusion(Some(fusion))
            .with_upsample(Some(PyramidResampleConfig::Transposed(
                ConvTranspose2dConfig::new([4, 4], [2, 2]).with_stride([2, 2]),
            )))
            .with_post(Some(post))
    }

    /// With a fusion, the steps read its finest output level: the map is
    /// `post(upsample(pre(fusion(levels)[0])))`.
    #[test]
    #[serial]
    fn test_fusion_first() {
        let device = cpu_device();
        let config = fused_config();
        assert_eq!(config.try_fused_channels().unwrap(), vec![5, 5, 5]);
        let head: PyramidMapHead = config.init(&device);
        assert_meta!([config, head] => { in_channels: vec![4, 6, 8], upsample_factor: [2, 2] });
        for meta in [&config as &dyn PyramidMapHeadMeta, &head] {
            assert_eq!(meta.try_fused_channels().unwrap(), vec![5, 5, 5]);
            assert_eq!(meta.try_out_channels().unwrap(), 2);
        }
        let levels = vec![
            seeded_tensor::<4>(1, [2, 4, 8, 12], Distribution::Default, &device),
            seeded_tensor::<4>(2, [2, 6, 4, 6], Distribution::Default, &device),
            seeded_tensor::<4>(3, [2, 8, 2, 3], Distribution::Default, &device),
        ];
        let fused = head.fusion.as_ref().unwrap().forward(levels.clone());
        let finest = fused.into_iter().next().unwrap();
        let expected = head.post.as_ref().unwrap().forward(
            head.upsample
                .as_ref()
                .unwrap()
                .forward(head.pre.forward(finest)),
        );
        let out = head.forward(levels);
        assert_eq!(out.dims(), [2, 2, 16, 24]);
        assert_tensors_close(&out, &expected, ROUNDING);
    }

    /// A fusion on other levels than the head's, and a merge or `pre` on the
    /// input levels' channels rather than the fusion's, are `Illegal`; the
    /// map's channels of the first are an error, not a panic.
    #[test]
    fn test_illegal_fusion() {
        let illegal =
            |field: &'static str| ErrorMatcher::illegal().constraint("PyramidMapHeadConfig", field);
        let mut config = fused_config();
        config.in_channels = vec![4, 6, 9];
        illegal("fusion").assert_err(&config.try_validate());
        illegal("fusion").assert_err(&config.try_out_channels());

        let mut config = fused_config();
        config.pre = conv([4, 4], 3);
        illegal("pre").assert_err(&config.try_validate());

        let mut config = fused_config();
        config.merge = vec![conv([6, 5], 1)];
        illegal("merge[0]").assert_err(&config.try_validate());
    }

    /// No levels; more merges than coarser levels; a merge, `pre` or `post`
    /// on the wrong channels or striding; a merge not to the finest level's
    /// channels; an inexact upsample, or one on the wrong channels, are
    /// `Illegal`.
    #[test]
    fn test_illegal() {
        let with = |f: fn(&mut PyramidMapHeadConfig)| {
            let mut config = config();
            f(&mut config);
            config.try_validate()
        };
        let illegal =
            |field: &'static str| ErrorMatcher::illegal().constraint("PyramidMapHeadConfig", field);
        illegal("in_channels").assert_err(&with(|c| c.in_channels.clear()));
        illegal("merge").assert_err(&with(|c| c.in_channels.truncate(2)));
        illegal("merge[1]").assert_err(&with(|c| c.merge[1] = conv([7, 4], 1)));
        illegal("merge[0]").assert_err(&with(|c| c.merge[0] = conv([6, 5], 1)));
        illegal("pre").assert_err(&with(|c| {
            c.pre = MapSeq2dConfig::convs(vec![ConvBlock2dConfig::new(
                Conv2dConfig::new([4, 5], [3, 3]).with_stride([2, 2]),
            )]);
        }));
        illegal("upsample").assert_err(&with(|c| {
            c.upsample = Some(PyramidResampleConfig::Transposed(
                ConvTranspose2dConfig::new([5, 5], [3, 3]).with_stride([2, 2]),
            ));
        }));
        illegal("upsample").assert_err(&with(|c| {
            c.upsample = Some(PyramidResampleConfig::Transposed(
                ConvTranspose2dConfig::new([6, 5], [2, 2]).with_stride([2, 2]),
            ));
        }));
        illegal("upsample").assert_err(&with(|c| {
            c.upsample = Some(PyramidResampleConfig::Steps(conv([5, 5], 1)));
        }));
        illegal("post").assert_err(&with(|c| c.post = Some(conv([4, 3], 1))));
        // A merge-free head of one level, no upsample, is legal.
        PyramidMapHeadConfig::new("map".to_string(), vec![4], vec![], conv([4, 7], 1))
            .try_validate()
            .unwrap();
    }
}
