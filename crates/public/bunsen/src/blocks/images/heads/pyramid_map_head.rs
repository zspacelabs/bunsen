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
    tensor::Device,
};

use crate::{
    blocks::{
        images::pyramid::{
            PyramidResample,
            PyramidResampleConfig,
            PyramidResampleMeta,
            assert_pyramid_levels,
        },
        maps::{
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

    /// The collapse steps' resamples, from level 1 on: each one's upsample
    /// to the finest level's resolution.
    fn collapse_resample_metas(&self) -> Vec<&dyn PyramidResampleMeta>;

    /// The steps over the collapsed finest level.
    fn pre_meta(&self) -> &dyn MapSeq2dMeta;

    /// The upsample after `pre`; `None` without one.
    fn upsample_meta(&self) -> Option<&dyn PyramidResampleMeta>;

    /// The steps after the upsample; `None` without them.
    fn post_meta(&self) -> Option<&dyn MapSeq2dMeta>;

    /// The map's channels: the finest level's through `pre`, the upsample
    /// and `post`.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause: no levels.
    fn try_out_channels(&self) -> BunsenResult<usize> {
        let finest =
            self.in_channels().first().copied().ok_or_else(|| {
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

/// [`PyramidCollapseStep`] Config: one coarser level's way into the finest,
/// `resample(refine(level))`.
#[derive(Config, Debug)]
pub struct PyramidCollapseStepConfig {
    /// The steps over the level, at its resolution, to the finest level's
    /// channels (through the resample).
    pub refine: MapSeq2dConfig,

    /// The exact upsample of the refined level to the finest level's
    /// resolution (a nearest one, an interpolation by whole factors, or a
    /// transposed conv whose kernel is its stride).
    pub resample: PyramidResampleConfig,
}

impl ModuleInit<PyramidCollapseStep> for PyramidCollapseStepConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<PyramidCollapseStep> {
        Ok(PyramidCollapseStep {
            refine: self.refine.try_init(device).context("refine")?,
            resample: self.resample.try_init(device).context("resample")?,
        })
    }
}

/// One coarser level's way into the finest level of a [`PyramidMapHead`]:
/// refined at its own resolution, then upsampled to the finest's, where the
/// head adds it.
///
/// Built by [`PyramidCollapseStepConfig`].
#[derive(Module, Debug)]
pub struct PyramidCollapseStep {
    /// The steps over the level.
    pub refine: MapSeq2d,

    /// The upsample to the finest level's resolution.
    pub resample: PyramidResample,
}

impl PyramidCollapseStep {
    /// `resample(refine(level))`.
    ///
    /// # Arguments
    ///
    /// - `level`: `[batch, channels, height, width]`.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, height · f_h, width · f_w]`, `f` the resample's
    /// [`upsample_factor`](PyramidResampleMeta::upsample_factor).
    pub fn forward(
        &self,
        level: Tensor<4>,
    ) -> Tensor<4> {
        self.resample.forward(self.refine.forward(level))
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

    /// The collapse of the coarser levels into the finest, from level 1 on:
    /// each level refined to the finest level's channels and upsampled to
    /// its resolution, then added to it. Fewer steps than coarser levels
    /// collapse the first; none reads the finest level alone.
    pub collapse: Vec<PyramidCollapseStepConfig>,

    /// The steps over the collapsed finest level, at its resolution.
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
    /// Validates the head: at least one level; no more collapse steps than
    /// coarser levels; each collapse step's `refine`, `pre` and `post`
    /// valid, keeping their input's resolution (stride 1) and taking the
    /// channels before them; each collapse step's resample exact, on its
    /// `refine`'s channels, to the finest level's channels; the upsample
    /// exact, on `pre`'s channels.
    ///
    /// Whether each collapse step's upsample factor meets its level's
    /// resolution is the levels' strides', which the model checks
    /// ([`DenseHeadMeta::try_set_strides`](crate::blocks::images::models::dense_prediction::DenseHeadMeta::try_set_strides)).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause naming the part.
    pub fn try_validate(&self) -> BunsenResult<()> {
        const OWNER: &str = "PyramidMapHeadConfig";
        let Some(&finest) = self.in_channels.first() else {
            return Err(ConstraintError::zero_or_empty(OWNER, "in_channels").into());
        };
        let coarser = self.in_channels.len() - 1;
        if self.collapse.len() > coarser {
            return Err(ConstraintError::new(
                OWNER,
                "collapse",
                Rule::Relation {
                    lhs: ("collapse steps".into(), format!("{}", self.collapse.len())),
                    op: "<=",
                    rhs: ("coarser levels".into(), format!("{coarser}")),
                },
            )
            .into());
        }
        for (i, step) in self.collapse.iter().enumerate() {
            let refined = step.refine.try_resident_at(
                OWNER,
                format!("collapse[{i}].refine").into(),
                self.in_channels[i + 1],
            )?;
            let out = step.resample.try_exact_upsample_at(
                OWNER,
                format!("collapse[{i}].resample").into(),
                refined,
            )?;
            if out != finest {
                return Err(ConstraintError::new(
                    OWNER,
                    format!("collapse[{i}]"),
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
            channels = upsample.try_exact_upsample_at(OWNER, "upsample".into(), channels)?;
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

    fn collapse_resample_metas(&self) -> Vec<&dyn PyramidResampleMeta> {
        self.collapse
            .iter()
            .map(|s| &s.resample as &dyn PyramidResampleMeta)
            .collect()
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
        let collapse = self
            .collapse
            .iter()
            .enumerate()
            .map(|(i, s)| s.try_init(device).with_context(|| format!("collapse[{i}]")))
            .collect::<BunsenResult<Vec<_>>>()?;
        Ok(PyramidMapHead {
            name: self.name.clone(),
            in_channels: self.in_channels.clone(),
            collapse,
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

/// One map from a feature pyramid: the coarser levels collapsed into the
/// finest (each refined, upsampled and added), then steps, an optional
/// exact upsample, and steps. An instance-segmenting detector's mask
/// prototypes are one, at twice the finest level's resolution; a semantic
/// segmenter's class map, another. A head with a feature pyramid network of
/// its own before it (a depth head's) is a
/// [`FusedDenseHead`](crate::blocks::images::models::dense_prediction::FusedDenseHead)
/// over one.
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

    /// The coarser levels' collapse steps, from level 1 on.
    pub collapse: Vec<PyramidCollapseStep>,

    /// The steps over the collapsed finest level.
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

    fn collapse_resample_metas(&self) -> Vec<&dyn PyramidResampleMeta> {
        self.collapse
            .iter()
            .map(|s| &s.resample as &dyn PyramidResampleMeta)
            .collect()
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
    /// The finest level with the coarser levels collapsed into it.
    ///
    /// # Arguments
    ///
    /// - `levels`: one `[batch, in_channels[l], height_l, width_l]` map per
    ///   level, finest first; each collapsed one's size times its collapse
    ///   step's upsample factor the finest's.
    ///
    /// # Returns
    ///
    /// `[batch, in_channels[0], height_0, width_0]`.
    pub fn forward_collapsed(
        &self,
        levels: Vec<Tensor<4>>,
    ) -> Tensor<4> {
        assert_pyramid_levels("PyramidMapHead", &levels, &self.in_channels);
        let mut levels = levels.into_iter();
        let mut collapsed = levels.next().expect("at least one level");
        for (step, level) in self.collapse.iter().zip(levels) {
            let up = step.forward(level);
            #[cfg(any(debug_assertions, test))]
            {
                let [batch, channels, height, width] = collapsed.dims();
                crate::contracts::assert_shape_contract!(
                    ["batch", "channels", "height", "width"],
                    &up.dims(),
                    &[
                        ("batch", batch),
                        ("channels", channels),
                        ("height", height),
                        ("width", width)
                    ]
                );
            }
            collapsed = collapsed + up;
        }
        collapsed
    }

    /// The map.
    ///
    /// # Arguments
    ///
    /// - `levels`: as [`forward_collapsed`](Self::forward_collapsed)'s.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, height_0 · f_h, width_0 · f_w]`, `f` the
    /// [`upsample_factor`](PyramidMapHeadMeta::upsample_factor).
    pub fn forward(
        &self,
        levels: Vec<Tensor<4>>,
    ) -> Tensor<4> {
        let mut x = self.pre.forward(self.forward_collapsed(levels));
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
        },
        tensor::{
            Distribution,
            module::interpolate,
            ops::{
                InterpolateMode,
                InterpolateOptions,
            },
        },
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            activation::BunsenActivationConfig,
            conv::ConvBlock2dConfig,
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

    /// A collapse step: a `1x1` conv block over `channels`, then a nearest
    /// upsample by `factor`.
    fn collapse(
        channels: [usize; 2],
        factor: usize,
    ) -> PyramidCollapseStepConfig {
        PyramidCollapseStepConfig::new(conv(channels, 1), PyramidResampleConfig::nearest(factor))
    }

    /// Three levels (4, 6, 8 channels), both coarser ones collapsed (by
    /// nearest upsamples x2 and x4), a `3x3` to 5, a transposed conv `2x2`
    /// stride 2 to 5, a `1x1` to 3.
    fn config() -> PyramidMapHeadConfig {
        PyramidMapHeadConfig::new(
            "prototypes".to_string(),
            vec![4, 6, 8],
            vec![collapse([6, 4], 2), collapse([8, 4], 4)],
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
            assert_eq!(meta.try_out_channels().unwrap(), 3);
            let factors: Vec<_> = meta
                .collapse_resample_metas()
                .iter()
                .map(|r| r.upsample_factor())
                .collect();
            assert_eq!(factors, vec![Some([2, 2]), Some([4, 4])]);
        }
        let plain = PyramidMapHeadConfig::new("map".to_string(), vec![4], vec![], conv([4, 7], 1));
        assert_eq!(plain.try_out_channels().unwrap(), 7);
        assert_eq!(plain.upsample_factor(), [1, 1]);
        assert!(plain.collapse_resample_metas().is_empty());
    }

    /// The forward is each coarser level refined, upsampled by nearest (each
    /// value repeated over its block: a nearest interpolation to the finest
    /// level's size) and added to the finest; then `pre`, the upsample and
    /// `post`, the map at twice the finest level's resolution.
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
        let to_finest = |x: Tensor<4>| {
            interpolate(
                x,
                InterpolateOptions::new(InterpolateMode::Nearest)
                    .with_align_corners(false)
                    .with_output_size([8, 12]),
            )
        };
        let refined: Vec<_> = head
            .collapse
            .iter()
            .zip(&levels[1..])
            .map(|(step, level)| step.refine.forward(level.clone()))
            .collect();
        let collapsed =
            levels[0].clone() + repeat(refined[0].clone(), 2) + repeat(refined[1].clone(), 4);
        let sized =
            levels[0].clone() + to_finest(refined[0].clone()) + to_finest(refined[1].clone());
        assert_tensors_close(&sized, &collapsed, ROUNDING);
        assert_tensors_close(
            &head.forward_collapsed(levels.clone()),
            &collapsed,
            ROUNDING,
        );

        expect_variant!(
            let PyramidResample::Transposed(up) = head.upsample.as_ref().unwrap(),
            "a transposed conv",
        );
        let expected = head
            .post
            .as_ref()
            .unwrap()
            .forward(up.forward(head.pre.forward(collapsed)));
        let out = head.forward(levels);
        assert_eq!(out.dims(), [2, 3, 16, 24]);
        assert_tensors_close(&out, &expected, ROUNDING);
    }

    /// No levels; more collapse steps than coarser levels; a refine, `pre`
    /// or `post` on the wrong channels or striding; a collapse step not to
    /// the finest level's channels; an inexact upsample or collapse
    /// resample, or one on the wrong channels, are `Constraint`.
    #[test]
    fn test_illegal() {
        let with = |f: fn(&mut PyramidMapHeadConfig)| {
            let mut config = config();
            f(&mut config);
            config.try_validate()
        };
        let illegal = |field: &'static str| {
            ErrorMatcher::constraint().constraint_on("PyramidMapHeadConfig", field)
        };
        illegal("in_channels").assert_err(&with(|c| c.in_channels.clear()));
        illegal("collapse").assert_err(&with(|c| c.in_channels.truncate(2)));
        illegal("collapse[1].refine").assert_err(&with(|c| c.collapse[1] = collapse([7, 4], 4)));
        illegal("collapse[0]").assert_err(&with(|c| c.collapse[0] = collapse([6, 5], 2)));
        illegal("collapse[0].resample").assert_err(&with(|c| {
            c.collapse[0].resample = PyramidResampleConfig::Steps(conv([4, 4], 1));
        }));
        illegal("collapse[0].resample").assert_err(&with(|c| {
            c.collapse[0].resample = PyramidResampleConfig::Transposed(
                ConvTranspose2dConfig::new([5, 4], [2, 2]).with_stride([2, 2]),
            );
        }));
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
        // A collapse-free head of one level, no upsample, is legal.
        PyramidMapHeadConfig::new("map".to_string(), vec![4], vec![], conv([4, 7], 1))
            .try_validate()
            .unwrap();
    }
}
