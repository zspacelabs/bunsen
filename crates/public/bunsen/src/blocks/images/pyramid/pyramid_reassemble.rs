//! `PyramidReassemble`: maps reassembled into a pyramid's levels.

use alloc::{
    borrow::Cow,
    format,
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

/// [`PyramidReassemble`] Meta: the channels of the maps it reads and of the
/// levels it returns, and the scale each level puts on its map's stride.
///
/// Implemented by [`PyramidReassembleConfig`] and [`PyramidReassemble`].
pub trait PyramidReassembleMeta {
    /// The input maps' channels, one map per level, finest level first.
    fn in_channels(&self) -> Vec<usize>;

    /// The output levels' channels, finest first.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, for a config whose levels do not chain
    /// ([`PyramidReassembleConfig::try_validate`]).
    fn try_out_channels(&self) -> BunsenResult<Vec<usize>>;

    /// Each level's stride over its input map's, `[height, width]`, finest
    /// first: its projection's stride times its resample's
    /// [`stride_scale`](PyramidResampleMeta::stride_scale) (`1/4` for a x4
    /// upsample, `2` for a stride-2 conv, `1` for none).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause on `levels[i].resample`, for a resample with
    /// no exact stride scale (a resize, an interpolation by other than whole
    /// factors, a transposed conv whose kernel is not its stride).
    fn try_stride_scales(&self) -> BunsenResult<Vec<[Ratio<usize>; 2]>>;

    /// The number of levels, in and out.
    fn levels(&self) -> usize {
        self.in_channels().len()
    }
}

/// A level's stride scale: its projection's stride times its resample's
/// scale (`1` for none); `None` when the resample has none.
fn level_stride_scale(
    project: &dyn MapSeq2dMeta,
    resample: Option<&dyn PyramidResampleMeta>,
) -> Option<[Ratio<usize>; 2]> {
    let [ph, pw] = project.stride().map(Ratio::from);
    let [rh, rw] = match resample {
        None => [Ratio::from(1); 2],
        Some(resample) => resample.stride_scale()?,
    };
    Some([ph * rh, pw * rw])
}

/// Each level's stride scale, or the first level's error.
fn try_stride_scales_of<'a>(
    owner: &'static str,
    levels: impl Iterator<Item = (&'a dyn MapSeq2dMeta, Option<&'a dyn PyramidResampleMeta>)>,
) -> BunsenResult<Vec<[Ratio<usize>; 2]>> {
    levels
        .enumerate()
        .map(|(i, (project, resample))| {
            level_stride_scale(project, resample).ok_or_else(|| {
                ConstraintError::custom(
                    owner,
                    format!("levels[{i}].resample"),
                    "a resample with an exact stride scale: an exact upsample (a transposed conv \
                     whose kernel is its stride, unpadded and undilated, or an interpolation by \
                     whole factors), or a sequence of steps",
                )
                .into()
            })
        })
        .collect()
}

/// [`PyramidReassembleLevel`] Config: one map's steps to its level,
/// `resample(project(map))`.
#[derive(Config, Debug)]
pub struct PyramidReassembleLevelConfig {
    /// The steps over the map: a `1x1` conv projection to the level's
    /// channels.
    pub project: MapSeq2dConfig,

    /// The resample after the projection, to the level's resolution: an
    /// exact upsample (a transposed conv whose kernel is its stride, or an
    /// interpolation by whole factors), or a sequence of steps (a strided
    /// conv); `None` keeps the projection's resolution.
    #[config(default = "None")]
    pub resample: Option<PyramidResampleConfig>,
}

impl PyramidReassembleLevelConfig {
    /// Validates the level as `owner`'s `field`, fed `channels`: the
    /// projection takes them, the resample the projection's. The level's
    /// output channels.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause on `field.project` or `field.resample`.
    pub fn try_out_channels_at(
        &self,
        owner: &'static str,
        field: &str,
        channels: usize,
    ) -> BunsenResult<usize> {
        let projected =
            self.project
                .try_out_channels_at(owner, format!("{field}.project").into(), channels)?;
        let resample_field: Cow<'static, str> = format!("{field}.resample").into();
        match &self.resample {
            None => Ok(projected),
            Some(PyramidResampleConfig::Steps(steps)) => {
                steps.try_out_channels_at(owner, resample_field, projected)
            }
            Some(resample) => match resample.in_channels() {
                Some(required) if required != projected => Err(ConstraintError::new(
                    owner,
                    resample_field,
                    Rule::Relation {
                        lhs: ("the projection's channels".into(), format!("{projected}")),
                        op: "==",
                        rhs: ("in_channels".into(), format!("{required}")),
                    },
                )
                .into()),
                _ => Ok(resample.out_channels_for(projected)),
            },
        }
    }

    /// The level's stride over its map's, `[height, width]`: the
    /// projection's stride times the resample's
    /// [`stride_scale`](PyramidResampleMeta::stride_scale); `None` when the
    /// resample has none.
    pub fn stride_scale(&self) -> Option<[Ratio<usize>; 2]> {
        level_stride_scale(
            &self.project,
            self.resample
                .as_ref()
                .map(|r| r as &dyn PyramidResampleMeta),
        )
    }
}

impl ModuleInit<PyramidReassembleLevel> for PyramidReassembleLevelConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<PyramidReassembleLevel> {
        Ok(PyramidReassembleLevel {
            project: self.project.try_init(device).context("project")?,
            resample: self
                .resample
                .as_ref()
                .map(|r| r.try_init(device))
                .transpose()
                .context("resample")?,
        })
    }
}

/// One map's steps to its pyramid level: a projection (a `1x1` conv to the
/// level's channels), then a resample to the level's resolution (a learned
/// upsample, a strided conv), or none.
///
/// Built by [`PyramidReassembleLevelConfig`].
#[derive(Module, Debug)]
pub struct PyramidReassembleLevel {
    /// The steps over the map.
    pub project: MapSeq2d,

    /// The resample after the projection; none when `None`.
    pub resample: Option<PyramidResample>,
}

impl PyramidReassembleLevel {
    /// The level's stride over its map's, as
    /// [`PyramidReassembleLevelConfig::stride_scale`].
    pub fn stride_scale(&self) -> Option<[Ratio<usize>; 2]> {
        level_stride_scale(
            &self.project,
            self.resample
                .as_ref()
                .map(|r| r as &dyn PyramidResampleMeta),
        )
    }

    /// `resample(project(map))`.
    ///
    /// # Arguments
    ///
    /// - `map`: `[batch, channels, height, width]`.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, height', width']`: the projection's
    /// resolution, resampled; a strided steps resample rounds as its steps
    /// do (a `3x3` stride-2 conv padded 1 takes 37 rows to 19).
    pub fn forward(
        &self,
        map: Tensor<4>,
    ) -> Tensor<4> {
        let projected = self.project.forward(map);
        match &self.resample {
            Some(resample) => resample.forward(projected),
            None => projected,
        }
    }
}

/// [`PyramidReassemble`] Config.
///
/// Implements [`PyramidReassembleMeta`].
#[derive(Config, Debug)]
pub struct PyramidReassembleConfig {
    /// The input maps' channels, one map per level, finest level first.
    pub in_channels: Vec<usize>,

    /// Each map's steps to its level, finest first.
    pub levels: Vec<PyramidReassembleLevelConfig>,
}

impl PyramidReassembleConfig {
    /// Validates the reassemble: at least one level, one per input map; each
    /// level taking its map's channels and chaining within; each resample
    /// with an exact stride scale.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause.
    pub fn try_validate(&self) -> BunsenResult<()> {
        self.try_out_channels()?;
        self.try_stride_scales()?;
        Ok(())
    }
}

impl PyramidReassembleMeta for PyramidReassembleConfig {
    fn in_channels(&self) -> Vec<usize> {
        self.in_channels.clone()
    }

    fn try_out_channels(&self) -> BunsenResult<Vec<usize>> {
        const OWNER: &str = "PyramidReassembleConfig";
        if self.in_channels.is_empty() {
            return Err(ConstraintError::zero_or_empty(OWNER, "in_channels").into());
        }
        if self.levels.len() != self.in_channels.len() {
            return Err(ConstraintError::new(
                OWNER,
                "levels",
                Rule::Relation {
                    lhs: ("levels".into(), format!("{}", self.levels.len())),
                    op: "==",
                    rhs: ("in_channels".into(), format!("{}", self.in_channels.len())),
                },
            )
            .into());
        }
        self.levels
            .iter()
            .zip(&self.in_channels)
            .enumerate()
            .map(|(i, (level, &channels))| {
                level.try_out_channels_at(OWNER, &format!("levels[{i}]"), channels)
            })
            .collect()
    }

    fn try_stride_scales(&self) -> BunsenResult<Vec<[Ratio<usize>; 2]>> {
        try_stride_scales_of(
            "PyramidReassembleConfig",
            self.levels.iter().map(|l| {
                (
                    &l.project as &dyn MapSeq2dMeta,
                    l.resample.as_ref().map(|r| r as &dyn PyramidResampleMeta),
                )
            }),
        )
    }
}

impl ModuleInit<PyramidReassemble> for PyramidReassembleConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<PyramidReassemble> {
        self.try_validate()?;
        let out_channels = self.try_out_channels()?;
        let levels = self
            .levels
            .iter()
            .enumerate()
            .map(|(i, l)| l.try_init(device).with_context(|| format!("levels[{i}]")))
            .collect::<BunsenResult<Vec<_>>>()?;
        Ok(PyramidReassemble {
            in_channels: self.in_channels.clone(),
            out_channels,
            levels,
        })
    }
}

/// Maps reassembled into a pyramid's levels, one level per map: each map
/// projected (a `1x1` conv to its level's channels), then resampled to its
/// level's resolution ([`PyramidReassembleLevel`]). Maps of one resolution
/// (a vision transformer's layers) become levels of several: a x4 and a x2
/// transposed conv, none, and a stride-2 conv take four stride-14 maps to
/// strides `7/2`, 7, 14 and 28.
///
/// Built by [`PyramidReassembleConfig`].
/// Implements [`PyramidReassembleMeta`].
///
/// ## Architecture
#[doc = architecture_doc!("pyramid_fusion/summary")]
///
/// See [Pyramid Fusion][mp:pyramid_fusion] for the rest: the reassemble
/// (DPT's stages, and the exact stride of each level), the resamples it
/// shares with the fusion, and the fusion that reads its levels.
///
/// [mp:pyramid_fusion]: https://zspacelabs.ai/bunsen/book/modelopedia/d-pyramid.html
#[derive(Module, Debug)]
pub struct PyramidReassemble {
    /// The input maps' channels, finest level first.
    #[module(skip)]
    pub in_channels: Vec<usize>,

    /// The output levels' channels, finest first.
    #[module(skip)]
    pub out_channels: Vec<usize>,

    /// Each map's steps to its level, finest first.
    pub levels: Vec<PyramidReassembleLevel>,
}

impl PyramidReassembleMeta for PyramidReassemble {
    fn in_channels(&self) -> Vec<usize> {
        self.in_channels.clone()
    }

    fn try_out_channels(&self) -> BunsenResult<Vec<usize>> {
        Ok(self.out_channels.clone())
    }

    fn try_stride_scales(&self) -> BunsenResult<Vec<[Ratio<usize>; 2]>> {
        try_stride_scales_of(
            "PyramidReassemble",
            self.levels.iter().map(|l| {
                (
                    &l.project as &dyn MapSeq2dMeta,
                    l.resample.as_ref().map(|r| r as &dyn PyramidResampleMeta),
                )
            }),
        )
    }
}

impl PyramidReassemble {
    /// Each map through its level's steps.
    ///
    /// # Arguments
    ///
    /// - `maps`: one `[batch, in_channels[i], height_i, width_i]` map per
    ///   level, finest level first.
    ///
    /// # Returns
    ///
    /// One `[batch, out_channels[i], height'_i, width'_i]` level per map,
    /// finest first ([`PyramidReassembleLevel::forward`]).
    pub fn forward(
        &self,
        maps: Vec<Tensor<4>>,
    ) -> Vec<Tensor<4>> {
        assert_pyramid_levels("PyramidReassemble", &maps, &self.in_channels);
        maps.into_iter()
            .zip(&self.levels)
            .map(|(map, level)| level.forward(map))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use burn::{
        nn::{
            conv::ConvTranspose2dConfig,
            interpolate::InterpolateMode,
        },
        tensor::{
            Distribution,
            module::{
                conv_transpose2d,
                conv2d,
            },
            ops::{
                ConvOptions,
                ConvTransposeOptions,
            },
        },
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            images::{
                models::dense_prediction::testing::{
                    toy_plain_conv,
                    toy_reassemble,
                },
                pyramid::{
                    PyramidResizeConfig,
                    PyramidResizeTarget,
                },
            },
            maps::MapStep2d,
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

    /// `n/d` on both axes.
    fn both(
        n: usize,
        d: usize,
    ) -> [Ratio<usize>; 2] {
        [Ratio::new(n, d); 2]
    }

    /// A sequence of one conv step's weight and bias.
    fn conv_params(seq: &MapSeq2d) -> (Tensor<4>, Option<Tensor<1>>) {
        expect_variant!(let MapStep2d::Conv(block) = &seq.steps[0], "a conv step");
        (
            block.conv.weight.val(),
            block.conv.bias.as_ref().map(|b| b.val()),
        )
    }

    /// `x` through a sequence of one conv step, by burn's `conv2d`: stride
    /// `stride`, padding `padding`.
    fn direct_conv(
        x: Tensor<4>,
        seq: &MapSeq2d,
        stride: usize,
        padding: usize,
    ) -> Tensor<4> {
        let (weight, bias) = conv_params(seq);
        conv2d(
            x,
            weight,
            bias,
            ConvOptions::new([stride; 2], [padding; 2], [1, 1], 1),
        )
    }

    /// The toy reassemble's config and module agree: four maps of 8
    /// channels to levels of 4, 5, 6 and 7, their strides scaled by `1/4`,
    /// `1/2`, 1 and 2.
    #[test]
    #[serial]
    fn test_meta() {
        let config = toy_reassemble(8);
        let module: PyramidReassemble = config.init(&cpu_device());
        let scales = vec![both(1, 4), both(1, 2), both(1, 1), both(2, 1)];
        assert_meta!([config, module] => {
            in_channels: vec![8; 4],
            levels: 4,
        });
        for meta in [&config as &dyn PyramidReassembleMeta, &module] {
            assert_eq!(meta.try_out_channels().unwrap(), vec![4, 5, 6, 7]);
            assert_eq!(meta.try_stride_scales().unwrap(), scales);
        }
        for ((config, module), scale) in config.levels.iter().zip(&module.levels).zip(&scales) {
            assert_eq!(config.stride_scale().as_ref(), Some(scale));
            assert_eq!(module.stride_scale().as_ref(), Some(scale));
        }
    }

    /// Each level is its projection (a `1x1` conv), then its resample, each
    /// by burn's own op: a x4 and a x2 transposed conv, none, and a `3x3`
    /// stride-2 conv padded 1 that takes the odd side 3 to 2.
    #[test]
    #[serial]
    fn test_forward_is_direct() {
        let device = cpu_device();
        let module: PyramidReassemble = toy_reassemble(8).init(&device);
        let maps: Vec<_> = (0..4)
            .map(|i| seeded_tensor::<4>(i, [2, 8, 3, 3], Distribution::Default, &device))
            .collect();
        let out = module.forward(maps.clone());

        let dims: Vec<_> = out.iter().map(|x| x.dims()).collect();
        assert_eq!(
            dims,
            vec![[2, 4, 12, 12], [2, 5, 6, 6], [2, 6, 3, 3], [2, 7, 2, 2]]
        );
        for (i, ((map, level), out)) in maps.into_iter().zip(&module.levels).zip(&out).enumerate() {
            let projected = direct_conv(map, &level.project, 1, 0);
            let expected = match (&level.resample, i) {
                (Some(PyramidResample::Transposed(conv)), 0 | 1) => {
                    let k = 4 >> i;
                    assert_eq!((conv.kernel_size, conv.stride), ([k; 2], [k; 2]));
                    conv_transpose2d(
                        projected,
                        conv.weight.val(),
                        conv.bias.as_ref().map(|b| b.val()),
                        ConvTransposeOptions::new([k; 2], [0, 0], [0, 0], [1, 1], 1),
                    )
                }
                (None, 2) => projected,
                (Some(PyramidResample::Steps(steps)), 3) => direct_conv(projected, steps, 2, 1),
                (resample, i) => panic!("level {i}: unexpected resample {resample:?}"),
            };
            assert_tensors_close(out, &expected, ROUNDING);
        }
    }

    /// A `3x3` stride-2 conv padded 1 takes an odd side up: DPT's 37 rows
    /// (518 / 14) to 19.
    #[test]
    #[serial]
    fn test_strided_conv_rounds_an_odd_side_up() {
        let device = cpu_device();
        let config = PyramidReassembleLevelConfig::new(toy_plain_conv([2, 3], 1, 1)).with_resample(
            Some(PyramidResampleConfig::Steps(toy_plain_conv([3, 3], 3, 2))),
        );
        assert_eq!(config.stride_scale(), Some(both(2, 1)));
        let level: PyramidReassembleLevel = config.init(&device);
        let map = seeded_tensor::<4>(7, [1, 2, 37, 37], Distribution::Default, &device);
        let out = level.forward(map.clone());
        assert_eq!(out.dims(), [1, 3, 19, 19]);
        let PyramidReassembleLevel {
            project,
            resample: Some(PyramidResample::Steps(steps)),
        } = &level
        else {
            panic!("a steps resample");
        };
        let expected = direct_conv(direct_conv(map, project, 1, 0), steps, 2, 1);
        assert_tensors_close(&out, &expected, ROUNDING);
    }

    /// No maps, a level count other than the maps', a projection or
    /// resample that does not take its input's channels, and a resample
    /// with no exact stride scale (a resize, a transposed conv whose kernel
    /// is not its stride) are `Constraint`; `try_init` refuses them.
    #[test]
    #[serial]
    fn test_illegal() {
        let with = |f: fn(&mut PyramidReassembleConfig)| {
            let mut config = toy_reassemble(8);
            f(&mut config);
            config
        };
        let check = |config: PyramidReassembleConfig, field: &'static str| {
            let matcher =
                ErrorMatcher::constraint().constraint_on("PyramidReassembleConfig", field);
            matcher.assert_err(&config.try_validate());
            matcher.assert_err(&config.try_init(&cpu_device()).map(|_| ()));
        };
        check(
            with(|c| {
                c.in_channels.clear();
                c.levels.clear();
            }),
            "in_channels",
        );
        check(with(|c| c.in_channels.push(8)), "levels");
        check(with(|c| c.in_channels[1] = 9), "levels[1].project");
        check(
            with(|c| {
                c.levels[0].resample = Some(PyramidResampleConfig::Transposed(
                    ConvTranspose2dConfig::new([5, 5], [4, 4]).with_stride([4, 4]),
                ));
            }),
            "levels[0].resample",
        );
        check(
            with(|c| {
                c.levels[3].resample =
                    Some(PyramidResampleConfig::Steps(toy_plain_conv([6, 7], 3, 2)));
            }),
            "levels[3].resample",
        );
        check(
            with(|c| {
                c.levels[1].resample =
                    Some(PyramidResampleConfig::Resize(PyramidResizeConfig::new(
                        PyramidResizeTarget::Neighbour,
                        InterpolateMode::Linear {
                            coordinate_transform:
                                burn::tensor::ops::CoordinateTransformMode::AlignCorners,
                        },
                    )));
            }),
            "levels[1].resample",
        );
        check(
            with(|c| {
                c.levels[1].resample = Some(PyramidResampleConfig::Transposed(
                    ConvTranspose2dConfig::new([5, 5], [4, 4])
                        .with_stride([2, 2])
                        .with_padding([1, 1]),
                ));
            }),
            "levels[1].resample",
        );
    }
}
