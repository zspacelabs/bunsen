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
use num_rational::Ratio;

use crate::{
    blocks::{
        images::pyramid::{
            PyramidResample,
            PyramidResampleConfig,
            PyramidResampleMeta,
            PyramidResizeTarget,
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

/// What a map head stage's resample is: an exact upsample, or a resize to
/// the input's size.
const STAGE_RESAMPLE_RULE: &str = "an exact upsample (a nearest one, an interpolation by whole \
                                   factors, or a transposed conv whose kernel is its stride, \
                                   unpadded and undilated) or a resize to the input's size";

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

    /// The steps over the collapsed finest level; `None` without them.
    fn pre_meta(&self) -> Option<&dyn MapSeq2dMeta>;

    /// The stages after `pre`, in order.
    fn stage_metas(&self) -> Vec<&dyn PyramidMapStageMeta>;

    /// The map's channels: the finest level's through `pre` and each stage.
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
        let channels = self
            .pre_meta()
            .map_or(finest, |pre| pre.out_channels_for(finest));
        Ok(self
            .stage_metas()
            .into_iter()
            .fold(channels, |channels, stage| {
                let resampled = stage.resample_meta().out_channels_for(channels);
                stage.refine_meta().out_channels_for(resampled)
            }))
    }

    /// The map's stride, `[height, width]`, for a finest level at stride
    /// `finest`: the finest level's through each stage's resample in turn.
    /// A resize to the input's size makes it `[1, 1]`, the input's own,
    /// exactly; an exact upsample divides it by its factor (a fraction when
    /// the factor does not divide it).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause on `stages[i].resample`: a stage's resample
    /// that is neither.
    fn try_map_stride(
        &self,
        finest: [Ratio<usize>; 2],
    ) -> BunsenResult<[Ratio<usize>; 2]> {
        let mut stride = finest;
        for (i, stage) in self.stage_metas().into_iter().enumerate() {
            let resample = stage.resample_meta();
            stride = if resample.resize_target() == Some(PyramidResizeTarget::Input) {
                [Ratio::from_integer(1); 2]
            } else if let Some([fh, fw]) = resample.upsample_factor() {
                [stride[0] / fh, stride[1] / fw]
            } else {
                return Err(ConstraintError::custom(
                    "PyramidMapHeadConfig",
                    format!("stages[{i}].resample"),
                    STAGE_RESAMPLE_RULE,
                )
                .into());
            };
        }
        Ok(stride)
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

/// [`PyramidMapStage`] Meta: its resample and the steps after it.
///
/// Implemented by [`PyramidMapStageConfig`] and [`PyramidMapStage`].
pub trait PyramidMapStageMeta {
    /// The resample.
    fn resample_meta(&self) -> &dyn PyramidResampleMeta;

    /// The steps after the resample.
    fn refine_meta(&self) -> &dyn MapSeq2dMeta;
}

/// [`PyramidMapStage`] Config: `refine(resample(map))`.
///
/// Implements [`PyramidMapStageMeta`].
#[derive(Config, Debug)]
pub struct PyramidMapStageConfig {
    /// The resample: an exact upsample (a nearest one, an interpolation by
    /// whole factors, or a transposed conv whose kernel is its stride), or a
    /// resize to the input's size
    /// ([`PyramidResizeTarget::Input`]).
    pub resample: PyramidResampleConfig,

    /// The steps after the resample, at its resolution (stride 1).
    pub refine: MapSeq2dConfig,
}

impl PyramidMapStageMeta for PyramidMapStageConfig {
    fn resample_meta(&self) -> &dyn PyramidResampleMeta {
        &self.resample
    }

    fn refine_meta(&self) -> &dyn MapSeq2dMeta {
        &self.refine
    }
}

impl ModuleInit<PyramidMapStage> for PyramidMapStageConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<PyramidMapStage> {
        Ok(PyramidMapStage {
            resample: self.resample.try_init(device).context("resample")?,
            refine: self.refine.try_init(device).context("refine")?,
        })
    }
}

/// One stage of a [`PyramidMapHead`] after its `pre` steps: the map
/// resampled (upsampled exactly, or resized to the input's size), then
/// refined at the new resolution.
///
/// Built by [`PyramidMapStageConfig`].
/// Implements [`PyramidMapStageMeta`].
#[derive(Module, Debug)]
pub struct PyramidMapStage {
    /// The resample.
    pub resample: PyramidResample,

    /// The steps after the resample.
    pub refine: MapSeq2d,
}

impl PyramidMapStageMeta for PyramidMapStage {
    fn resample_meta(&self) -> &dyn PyramidResampleMeta {
        &self.resample
    }

    fn refine_meta(&self) -> &dyn MapSeq2dMeta {
        &self.refine
    }
}

impl PyramidMapStage {
    /// `refine(resample(map))`.
    ///
    /// # Arguments
    ///
    /// - `map`: `[batch, channels, height, width]`.
    /// - `input_size`: the input image's `[height, width]`, the size a resize
    ///   to the input's size returns; an exact upsample does not read it.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, height · f_h, width · f_w]` for an exact
    /// upsample by `f`; `[batch, out_channels, input_size[0],
    /// input_size[1]]` for a resize.
    pub fn forward(
        &self,
        map: Tensor<4>,
        input_size: [usize; 2],
    ) -> Tensor<4> {
        self.refine
            .forward(self.resample.forward_to(map, input_size))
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

    /// The steps over the collapsed finest level, at its resolution; none
    /// when `None`.
    #[config(default = "None")]
    pub pre: Option<MapSeq2dConfig>,

    /// The stages after `pre`, in order: each a resample (an exact upsample,
    /// or a resize to the input's size: at most one stage's), then steps at
    /// its resolution.
    #[config(default = "Vec::new()")]
    pub stages: Vec<PyramidMapStageConfig>,
}

impl PyramidMapHeadConfig {
    /// Validates the head: at least one level; no more collapse steps than
    /// coarser levels; each collapse step's `refine`, `pre` and each stage's
    /// `refine` valid, keeping their input's resolution (stride 1) and
    /// taking the channels before them; each collapse step's resample
    /// exact, on its `refine`'s channels, to the finest level's channels;
    /// each stage's resample an exact upsample on the channels before it,
    /// or a resize to the input's size, at most one stage's.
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
        let mut channels = match &self.pre {
            Some(pre) => pre.try_resident_at(OWNER, "pre".into(), finest)?,
            None => finest,
        };
        let mut resize = None;
        for (i, stage) in self.stages.iter().enumerate() {
            let field = format!("stages[{i}].resample");
            channels = if stage.resample.resize_target() == Some(PyramidResizeTarget::Input) {
                if let Some(first) = resize {
                    return Err(ConstraintError::custom(
                        OWNER,
                        field,
                        format!(
                            "stages[{first}] already resizes to the input's size: at most one \
                             stage does"
                        ),
                    )
                    .into());
                }
                resize = Some(i);
                stage.resample.out_channels_for(channels)
            } else if stage.resample.upsample_factor().is_some() {
                stage
                    .resample
                    .try_exact_upsample_at(OWNER, field.into(), channels)?
            } else {
                return Err(ConstraintError::custom(OWNER, field, STAGE_RESAMPLE_RULE).into());
            };
            channels = stage.refine.try_resident_at(
                OWNER,
                format!("stages[{i}].refine").into(),
                channels,
            )?;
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

    fn pre_meta(&self) -> Option<&dyn MapSeq2dMeta> {
        self.pre.as_ref().map(|p| p as &dyn MapSeq2dMeta)
    }

    fn stage_metas(&self) -> Vec<&dyn PyramidMapStageMeta> {
        self.stages
            .iter()
            .map(|s| s as &dyn PyramidMapStageMeta)
            .collect()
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
        // Drawn in order: collapse, `pre`, then each stage.
        let pre = self
            .pre
            .as_ref()
            .map(|p| p.try_init(device))
            .transpose()
            .context("pre")?;
        let stages = self
            .stages
            .iter()
            .enumerate()
            .map(|(i, s)| s.try_init(device).with_context(|| format!("stages[{i}]")))
            .collect::<BunsenResult<Vec<_>>>()?;
        Ok(PyramidMapHead {
            name: self.name.clone(),
            in_channels: self.in_channels.clone(),
            collapse,
            pre,
            stages,
        })
    }
}

/// One map from a feature pyramid: the coarser levels collapsed into the
/// finest (each refined, upsampled and added), then optional steps, then
/// stages, each a resample and steps at its resolution. A stage's resample
/// is an exact upsample, or a resize to the input image's size (given at
/// run time), for a map at the input's resolution whatever its size. An
/// instance-segmenting detector's mask prototypes are one, a stage of a
/// transposed conv to twice the finest level's resolution; a semantic
/// segmenter's class map, another, without stages. A head with a feature
/// pyramid network of its own before it (a depth head's) is a
/// [`FusedDenseHead`](crate::blocks::images::models::dense_prediction::FusedDenseHead)
/// over one.
///
/// Built by [`PyramidMapHeadConfig`].
/// Implements [`PyramidMapHeadMeta`].
///
/// ## Architecture
#[doc = architecture_doc!("dense_heads/summary")]
///
/// See [Dense Heads][mp:dense_heads] for the rest: the collapse, the
/// stages and the map's stride; the map heads of YOLO26 and DPT, and the
/// resize that sizes DPT's to the input; and the fused head.
///
/// [mp:dense_heads]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html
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
    pub pre: Option<MapSeq2d>,

    /// The stages after `pre`, in order.
    pub stages: Vec<PyramidMapStage>,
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

    fn pre_meta(&self) -> Option<&dyn MapSeq2dMeta> {
        self.pre.as_ref().map(|p| p as &dyn MapSeq2dMeta)
    }

    fn stage_metas(&self) -> Vec<&dyn PyramidMapStageMeta> {
        self.stages
            .iter()
            .map(|s| s as &dyn PyramidMapStageMeta)
            .collect()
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
    /// - `input_size`: the input image's `[height, width]`, which a stage's
    ///   resize to the input's size returns.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, height, width]`: the finest level's size
    /// times each stage's upsample factor, or from a stage that resizes to
    /// the input's size, `input_size` times each later stage's factor.
    pub fn forward(
        &self,
        levels: Vec<Tensor<4>>,
        input_size: [usize; 2],
    ) -> Tensor<4> {
        let collapsed = self.forward_collapsed(levels);
        let map = match &self.pre {
            Some(pre) => pre.forward(collapsed),
            None => collapsed,
        };
        self.stages
            .iter()
            .fold(map, |map, stage| stage.forward(map, input_size))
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
        tensor::{
            Distribution,
            module::interpolate,
            ops::InterpolateOptions,
        },
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            activation::BunsenActivationConfig,
            conv::ConvBlock2dConfig,
            images::pyramid::PyramidResizeConfig,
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

    /// A transposed conv `2x2` stride 2 over `channels`: an exact x2.
    fn transposed(channels: [usize; 2]) -> PyramidResampleConfig {
        PyramidResampleConfig::Transposed(
            ConvTranspose2dConfig::new(channels, [2, 2]).with_stride([2, 2]),
        )
    }

    /// A bilinear resize to `target`'s size, corner-aligned.
    fn resize(target: PyramidResizeTarget) -> PyramidResampleConfig {
        PyramidResampleConfig::Resize(PyramidResizeConfig::new(
            target,
            InterpolateMode::Linear {
                coordinate_transform: burn::tensor::ops::CoordinateTransformMode::AlignCorners,
            },
        ))
    }

    /// Three levels (4, 6, 8 channels), both coarser ones collapsed (by
    /// nearest upsamples x2 and x4), a `3x3` to 5, then one stage: a
    /// transposed conv `2x2` stride 2 to 5, a `1x1` to 3.
    fn config() -> PyramidMapHeadConfig {
        PyramidMapHeadConfig::new(
            "prototypes".to_string(),
            vec![4, 6, 8],
            vec![collapse([6, 4], 2), collapse([8, 4], 4)],
        )
        .with_pre(Some(conv([4, 5], 3)))
        .with_stages(vec![PyramidMapStageConfig::new(
            transposed([5, 5]),
            conv([5, 3], 1),
        )])
    }

    /// One level of 6 channels, no `pre`, and DPT's head's two stages: a x2
    /// bilinear corner-aligned interpolation and a `3x3` to 3; a resize to
    /// the input's size and a `3x3` to 2, then a `1x1` to 1.
    fn staged_config() -> PyramidMapHeadConfig {
        PyramidMapHeadConfig::new("depth".to_string(), vec![6], vec![]).with_stages(vec![
            PyramidMapStageConfig::new(
                PyramidResampleConfig::Interpolate(
                    Interpolate2dConfig::new()
                        .with_scale_factor(Some([2.0, 2.0]))
                        .with_mode(InterpolateMode::Linear {
                            coordinate_transform:
                                burn::tensor::ops::CoordinateTransformMode::AlignCorners,
                        }),
                ),
                conv([6, 3], 3),
            ),
            PyramidMapStageConfig::new(
                resize(PyramidResizeTarget::Input),
                MapSeq2dConfig::new(
                    [conv([3, 2], 3), conv([2, 1], 1)]
                        .into_iter()
                        .flat_map(|c| c.steps)
                        .collect(),
                ),
            ),
        ])
    }

    /// Strides of `n / d` on both axes.
    fn stride(
        n: usize,
        d: usize,
    ) -> [Ratio<usize>; 2] {
        [Ratio::new(n, d); 2]
    }

    #[test]
    fn test_meta() {
        let config = config();
        let head: PyramidMapHead = config.init(&cpu_device());
        assert_meta!([config, head] => {
            in_channels: vec![4, 6, 8],
            name: "prototypes",
        });
        for meta in [&config as &dyn PyramidMapHeadMeta, &head] {
            assert_eq!(meta.try_out_channels().unwrap(), 3);
            let factors: Vec<_> = meta
                .collapse_resample_metas()
                .iter()
                .map(|r| r.upsample_factor())
                .collect();
            assert_eq!(factors, vec![Some([2, 2]), Some([4, 4])]);
            assert_eq!(meta.pre_meta().unwrap().stride(), [1, 1]);
            let stages = meta.stage_metas();
            assert_eq!(stages.len(), 1);
            assert_eq!(stages[0].resample_meta().upsample_factor(), Some([2, 2]));
            assert_eq!(stages[0].refine_meta().out_channels_for(5), 3);
            assert_eq!(meta.try_map_stride(stride(4, 1)).unwrap(), stride(2, 1));
            assert_eq!(meta.try_map_stride(stride(7, 2)).unwrap(), stride(7, 4));
        }
        let plain = PyramidMapHeadConfig::new("map".to_string(), vec![4], vec![])
            .with_pre(Some(conv([4, 7], 1)));
        assert_eq!(plain.try_out_channels().unwrap(), 7);
        assert_eq!(plain.try_map_stride(stride(4, 1)).unwrap(), stride(4, 1));
        assert!(plain.collapse_resample_metas().is_empty());
        assert!(plain.stage_metas().is_empty());
        let bare = PyramidMapHeadConfig::new("map".to_string(), vec![4], vec![]);
        bare.try_validate().unwrap();
        assert!(bare.pre_meta().is_none());
        assert_eq!(bare.try_out_channels().unwrap(), 4);
    }

    /// A staged head's map is at the input's stride (1) from its resize on,
    /// whatever the finest level's; before it, the x2 halves the stride. Its
    /// channels run through each stage.
    #[test]
    fn test_staged_meta() {
        let config = staged_config();
        config.try_validate().unwrap();
        let head: PyramidMapHead = config.init(&cpu_device());
        for meta in [&config as &dyn PyramidMapHeadMeta, &head] {
            assert!(meta.pre_meta().is_none());
            assert_eq!(meta.try_out_channels().unwrap(), 1);
            let stages = meta.stage_metas();
            assert_eq!(
                stages
                    .iter()
                    .map(|s| s.resample_meta().resize_target())
                    .collect::<Vec<_>>(),
                vec![None, Some(PyramidResizeTarget::Input)]
            );
            for finest in [stride(7, 2), stride(4, 1)] {
                assert_eq!(meta.try_map_stride(finest).unwrap(), stride(1, 1));
            }
        }
        let mut upsampled_after = config.clone();
        upsampled_after.stages.push(PyramidMapStageConfig::new(
            PyramidResampleConfig::nearest(2),
            conv([1, 1], 1),
        ));
        upsampled_after.try_validate().unwrap();
        assert_eq!(
            upsampled_after.try_map_stride(stride(7, 2)).unwrap(),
            stride(1, 2)
        );
    }

    /// `x` interpolated bilinearly, corner-aligned, to `size`.
    fn bilinear(
        x: Tensor<4>,
        size: [usize; 2],
    ) -> Tensor<4> {
        interpolate(
            x,
            InterpolateOptions::new(
                InterpolateMode::Linear {
                    coordinate_transform: burn::tensor::ops::CoordinateTransformMode::AlignCorners,
                }
                .into(),
            )
            .with_output_size(size),
        )
    }

    /// The forward is each coarser level refined, upsampled by nearest (each
    /// value repeated over its block: a nearest interpolation to the finest
    /// level's size) and added to the finest; then `pre` and the stage, the
    /// map at twice the finest level's resolution. A head without a resize
    /// does not read the input size.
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
                InterpolateOptions::new(InterpolateMode::Nearest.into()).with_output_size([8, 12]),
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

        let stage = &head.stages[0];
        expect_variant!(
            let PyramidResample::Transposed(up) = &stage.resample,
            "a transposed conv",
        );
        let expected = stage
            .refine
            .forward(up.forward(head.pre.as_ref().unwrap().forward(collapsed)));
        for input_size in [[32, 48], [5, 7]] {
            let out = head.forward(levels.clone(), input_size);
            assert_eq!(out.dims(), [2, 3, 16, 24]);
            assert_tensors_close(&out, &expected, ROUNDING);
        }
    }

    /// A staged head on one non-square level (12x16, stride `7/2` of a
    /// 42x56 input) is the x2 interpolation, its steps, the resize to the
    /// input's size and its steps, directly: a map of the input's size.
    #[test]
    #[serial]
    fn test_staged_forward_to_the_input_size() {
        let device = cpu_device();
        let head: PyramidMapHead = staged_config().init(&device);
        let level = seeded_tensor::<4>(4, [2, 6, 12, 16], Distribution::Default, &device);
        let doubled = head.stages[0]
            .refine
            .forward(bilinear(level.clone(), [24, 32]));
        let expected = head.stages[1].refine.forward(bilinear(doubled, [42, 56]));
        let out = head.forward(vec![level], [42, 56]);
        assert_eq!(out.dims(), [2, 1, 42, 56]);
        assert_tensors_close(&out, &expected, ROUNDING);
    }

    /// No levels; more collapse steps than coarser levels; a refine, `pre`
    /// or stage refine on the wrong channels or striding; a collapse step
    /// not to the finest level's channels; an inexact collapse resample or
    /// stage resample, or one on the wrong channels; a stage's resize to
    /// the neighbour's size, and a second stage's resize to the input's,
    /// are `Constraint`.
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
            c.collapse[0].resample = transposed([5, 4]);
        }));
        illegal("pre").assert_err(&with(|c| {
            c.pre = Some(MapSeq2dConfig::convs(vec![ConvBlock2dConfig::new(
                Conv2dConfig::new([4, 5], [3, 3]).with_stride([2, 2]),
            )]));
        }));
        illegal("stages[0].resample").assert_err(&with(|c| {
            c.stages[0].resample = PyramidResampleConfig::Transposed(
                ConvTranspose2dConfig::new([5, 5], [3, 3]).with_stride([2, 2]),
            );
        }));
        illegal("stages[0].resample").assert_err(&with(|c| {
            c.stages[0].resample = transposed([6, 5]);
        }));
        illegal("stages[0].resample").assert_err(&with(|c| {
            c.stages[0].resample = PyramidResampleConfig::Steps(conv([5, 5], 1));
        }));
        illegal("stages[0].resample")
            .message_contains("resize to the input's size")
            .assert_err(&with(|c| {
                c.stages[0].resample = resize(PyramidResizeTarget::Neighbour);
            }));
        illegal("stages[0].refine").assert_err(&with(|c| c.stages[0].refine = conv([4, 3], 1)));
        illegal("stages[1].resample")
            .message_contains("stages[0]")
            .assert_err(&with(|c| {
                c.stages[0].resample = resize(PyramidResizeTarget::Input);
                c.stages.push(PyramidMapStageConfig::new(
                    resize(PyramidResizeTarget::Input),
                    conv([3, 3], 1),
                ));
            }));
        // An inexact stage resample has no map stride.
        let mut neighbour = config();
        neighbour.stages[0].resample = resize(PyramidResizeTarget::Neighbour);
        illegal("stages[0].resample").assert_err(&neighbour.try_map_stride(stride(4, 1)));
        // A collapse-free head of one level, no stages, is legal.
        PyramidMapHeadConfig::new("map".to_string(), vec![4], vec![])
            .with_pre(Some(conv([4, 7], 1)))
            .try_validate()
            .unwrap();
    }
}
