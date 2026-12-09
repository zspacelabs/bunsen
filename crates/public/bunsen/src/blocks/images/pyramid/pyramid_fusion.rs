//! `PyramidFusion`: a feature pyramid's levels mixed along passes.

use alloc::{
    format,
    vec,
    vec::Vec,
};

use burn::{
    config::Config,
    module::Module,
    nn::{
        conv::{
            ConvTranspose2d,
            ConvTranspose2dConfig,
        },
        interpolate::{
            Interpolate2d,
            Interpolate2dConfig,
            InterpolateMode,
        },
    },
    prelude::Tensor,
    tensor::Device,
};

use crate::{
    blocks::maps::{
        MapSeq2d,
        MapSeq2dConfig,
        MapSeq2dMeta,
    },
    burner::module::ModuleInit,
    contracts::{
        assert_shape_contract,
        unpack_shape_contract,
    },
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
};

/// [`PyramidFusion`] Meta: the channels of the pyramid it reads and of the
/// one it returns, finest level first.
///
/// Implemented by [`PyramidFusionConfig`] and [`PyramidFusion`].
pub trait PyramidFusionMeta {
    /// The input levels' channels, finest first.
    fn in_channels(&self) -> Vec<usize>;

    /// The output levels' channels, finest first.
    fn out_channels(&self) -> Vec<usize>;

    /// The number of levels, in and out.
    fn levels(&self) -> usize {
        self.in_channels().len()
    }
}

/// The order a [`PyramidPass`] walks the levels in.
#[derive(Config, Debug, Copy, PartialEq, Eq)]
pub enum PyramidDirection {
    /// Coarsest to finest: each level takes the coarser level's result,
    /// resampled up.
    TopDown,

    /// Finest to coarsest: each level takes the finer level's result,
    /// resampled down.
    BottomUp,
}

/// [`PyramidResample`] Config.
#[derive(Config, Debug)]
pub enum PyramidResampleConfig {
    /// A nearest-neighbour upsample by this factor on both axes.
    Nearest(usize),

    /// A sequence of steps: a strided conv block, to resample down.
    Steps(MapSeq2dConfig),

    /// A transposed conv: a learned upsample. Its kernel the size of its
    /// stride, unpadded and undilated, it multiplies the resolution by its
    /// stride exactly.
    Transposed(ConvTranspose2dConfig),
}

impl PyramidResampleConfig {
    /// The output channels for `in_channels` input channels.
    pub fn out_channels_for(
        &self,
        in_channels: usize,
    ) -> usize {
        match self {
            Self::Nearest(_) => in_channels,
            Self::Steps(steps) => steps.out_channels_for(in_channels),
            Self::Transposed(c) => c.channels[1],
        }
    }

    /// The input channels it requires; `None` when it takes any (a nearest
    /// upsample).
    pub fn in_channels(&self) -> Option<usize> {
        match self {
            Self::Nearest(_) => None,
            Self::Steps(steps) => steps.in_channels(),
            Self::Transposed(c) => Some(c.channels[0]),
        }
    }

    /// The factor it multiplies the resolution by, `[height, width]`, when it
    /// upsamples exactly: a nearest upsample, or a transposed conv whose
    /// kernel is its stride, unpadded and undilated. `None` otherwise (a
    /// sequence of steps, or another transposed conv).
    pub fn upsample_factor(&self) -> Option<[usize; 2]> {
        match self {
            Self::Nearest(factor) => (*factor > 0).then_some([*factor, *factor]),
            Self::Steps(_) => None,
            Self::Transposed(c) => (c.kernel_size == c.stride
                && c.padding == [0, 0]
                && c.padding_out == [0, 0]
                && c.dilation == [1, 1]
                && c.stride.iter().all(|&s| s > 0))
            .then_some(c.stride),
        }
    }
}

impl ModuleInit<PyramidResample> for PyramidResampleConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<PyramidResample> {
        Ok(match self {
            Self::Nearest(factor) => {
                if *factor == 0 {
                    return Err(
                        ConstraintError::zero_or_empty("PyramidResampleConfig", "Nearest").into(),
                    );
                }
                let factor = *factor as f32;
                PyramidResample::Nearest(
                    Interpolate2dConfig::new()
                        .with_scale_factor(Some([factor, factor]))
                        .with_mode(InterpolateMode::Nearest)
                        .with_align_corners(false)
                        .init(),
                )
            }
            Self::Steps(steps) => PyramidResample::Steps(steps.try_init(device)?),
            Self::Transposed(c) => PyramidResample::Transposed(c.init(device)),
        })
    }
}

/// The resample a [`PyramidStep`] applies to the level it carries: to the
/// resolution of the level it merges with.
///
/// Built by [`PyramidResampleConfig`].
// A few per fusion: the variants' size gap costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
#[derive(Module, Debug)]
pub enum PyramidResample {
    /// A nearest-neighbour upsample.
    Nearest(Interpolate2d),

    /// A sequence of steps.
    Steps(MapSeq2d),

    /// A transposed conv.
    Transposed(ConvTranspose2d),
}

impl PyramidResample {
    /// The output channels for `in_channels` input channels.
    pub fn out_channels_for(
        &self,
        in_channels: usize,
    ) -> usize {
        match self {
            Self::Nearest(_) => in_channels,
            Self::Steps(steps) => steps.out_channels_for(in_channels),
            Self::Transposed(conv) => conv.weight.dims()[1] * conv.groups,
        }
    }

    /// Resamples `input`: `[batch, channels, height, width]`.
    pub fn forward(
        &self,
        input: Tensor<4>,
    ) -> Tensor<4> {
        match self {
            Self::Nearest(up) => up.forward(input),
            Self::Steps(steps) => steps.forward(input),
            Self::Transposed(conv) => conv.forward(input),
        }
    }
}

/// [`PyramidStep`] Config: one level's update in a pass,
/// `fuse(cat(resample(carried), level))`.
#[derive(Config, Debug)]
pub struct PyramidStepConfig {
    /// The resample of the carried level, to this level's resolution.
    pub resample: PyramidResampleConfig,

    /// The steps over the concatenation of the resampled carried level and
    /// this level, in that order.
    pub fuse: MapSeq2dConfig,
}

impl ModuleInit<PyramidStep> for PyramidStepConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<PyramidStep> {
        Ok(PyramidStep {
            resample: self.resample.try_init(device).context("resample")?,
            fuse: self.fuse.try_init(device).context("fuse")?,
        })
    }
}

/// One level's update in a [`PyramidPass`]: the carried level resampled,
/// concatenated before this level, and fused.
///
/// Built by [`PyramidStepConfig`].
#[derive(Module, Debug)]
pub struct PyramidStep {
    /// The resample of the carried level.
    pub resample: PyramidResample,

    /// The steps over the concatenation.
    pub fuse: MapSeq2d,
}

impl PyramidStep {
    /// `fuse(cat(resample(carried), level))`.
    ///
    /// # Arguments
    ///
    /// - `carried`: the neighbouring level's result, `[batch, carried_channels,
    ///   h, w]`.
    /// - `level`: this level, `[batch, channels, height, width]`; the resampled
    ///   carried level must have its resolution.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, height, width]`.
    pub fn forward(
        &self,
        carried: Tensor<4>,
        level: Tensor<4>,
    ) -> Tensor<4> {
        let carried = self.resample.forward(carried);
        let [batch, height, width] = unpack_shape_contract!(
            ["batch", "channels", "height", "width"],
            &level.dims(),
            &["batch", "height", "width"]
        );
        assert_shape_contract!(
            ["batch", "channels", "height", "width"],
            &carried.dims(),
            &[("batch", batch), ("height", height), ("width", width)]
        );
        self.fuse.forward(Tensor::cat(vec![carried, level], 1))
    }
}

/// [`PyramidPass`] Config: a walk over the levels in one direction.
#[derive(Config, Debug)]
pub struct PyramidPassConfig {
    /// The walk's direction.
    pub direction: PyramidDirection,

    /// One step per level after the walk's first, in the walk's order: a
    /// top-down pass's first step updates the second-coarsest level, a
    /// bottom-up pass's the second-finest.
    pub steps: Vec<PyramidStepConfig>,
}

impl PyramidPassConfig {
    /// The levels' channels after the pass, for levels of `in_channels`
    /// (finest first).
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal), with a
    /// [`ConstraintError`] cause: a step count other than one less than the
    /// levels, a resample's steps that do not take the carried level's
    /// channels, or a fuse that does not take the concatenation's.
    pub fn try_out_channels(
        &self,
        in_channels: &[usize],
    ) -> BunsenResult<Vec<usize>> {
        let levels = in_channels.len();
        if self.steps.len() + 1 != levels {
            return Err(ConstraintError::new(
                "PyramidPassConfig",
                "steps",
                Rule::Relation {
                    lhs: ("steps".into(), format!("{}", self.steps.len())),
                    op: "==",
                    rhs: ("levels - 1".into(), format!("{}", levels.saturating_sub(1))),
                },
            )
            .into());
        }
        let mut out = in_channels.to_vec();
        for (index, (step, level)) in self
            .steps
            .iter()
            .zip(walk(self.direction, levels))
            .enumerate()
        {
            let carried = out[carried_level(self.direction, level)];
            if let PyramidResampleConfig::Steps(steps) = &step.resample {
                steps.try_validate()?;
            }
            if let Some(required) = step.resample.in_channels()
                && required != carried
            {
                return Err(ConstraintError::new(
                    "PyramidPassConfig",
                    format!("steps[{index}].resample"),
                    Rule::Chain {
                        index,
                        out: format!("{carried} channels"),
                        r#in: format!("{required} channels"),
                    },
                )
                .into());
            }
            let concat = step.resample.out_channels_for(carried) + in_channels[level];
            step.fuse.try_validate()?;
            if let Some(required) = step.fuse.in_channels()
                && required != concat
            {
                return Err(ConstraintError::new(
                    "PyramidPassConfig",
                    format!("steps[{index}].fuse"),
                    Rule::Chain {
                        index,
                        out: format!("{concat} channels"),
                        r#in: format!("{required} channels"),
                    },
                )
                .into());
            }
            out[level] = step.fuse.out_channels_for(concat);
        }
        Ok(out)
    }
}

/// The levels a pass of `levels` levels updates, in its order: every level
/// but the one it starts from.
fn walk(
    direction: PyramidDirection,
    levels: usize,
) -> Vec<usize> {
    match direction {
        PyramidDirection::TopDown => (0..levels.saturating_sub(1)).rev().collect(),
        PyramidDirection::BottomUp => (1..levels).collect(),
    }
}

/// The level whose result a pass carries into `level`: the next coarser one
/// top-down, the next finer one bottom-up.
fn carried_level(
    direction: PyramidDirection,
    level: usize,
) -> usize {
    match direction {
        PyramidDirection::TopDown => level + 1,
        PyramidDirection::BottomUp => level - 1,
    }
}

impl ModuleInit<PyramidPass> for PyramidPassConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<PyramidPass> {
        let steps = self
            .steps
            .iter()
            .enumerate()
            .map(|(i, s)| s.try_init(device).with_context(|| format!("steps[{i}]")))
            .collect::<BunsenResult<Vec<_>>>()?;
        Ok(PyramidPass {
            direction: self.direction,
            steps,
        })
    }
}

/// A walk over a pyramid's levels in one direction. The level it starts
/// from passes through; each later level becomes
/// `fuse(cat(resample(carried), level))`, where `carried` is the neighbouring
/// level's result.
///
/// Built by [`PyramidPassConfig`].
#[derive(Module, Debug)]
pub struct PyramidPass {
    /// The walk's direction.
    #[module(skip)]
    pub direction: PyramidDirection,

    /// One step per level after the walk's first, in the walk's order.
    pub steps: Vec<PyramidStep>,
}

impl PyramidPass {
    /// Applies the pass.
    ///
    /// # Arguments
    ///
    /// - `levels`: one `[batch, channels, height, width]` map per level, finest
    ///   first; one more than the pass's steps.
    ///
    /// # Returns
    ///
    /// The updated levels, finest first.
    pub fn forward(
        &self,
        levels: Vec<Tensor<4>>,
    ) -> Vec<Tensor<4>> {
        assert_eq!(
            levels.len(),
            self.steps.len() + 1,
            "a pass of {} steps takes {} levels",
            self.steps.len(),
            self.steps.len() + 1
        );
        let mut out: Vec<Option<Tensor<4>>> = levels.into_iter().map(Some).collect();
        let order = walk(self.direction, out.len());
        for (step, level) in self.steps.iter().zip(order) {
            let carried = out[carried_level(self.direction, level)]
                .clone()
                .expect("the carried level is present");
            let this = out[level].take().expect("each level is updated once");
            out[level] = Some(step.forward(carried, this));
        }
        out.into_iter()
            .map(|t| t.expect("every level is present"))
            .collect()
    }
}

/// [`PyramidFusion`] Config.
///
/// Implements [`PyramidFusionMeta`].
#[derive(Config, Debug)]
pub struct PyramidFusionConfig {
    /// The input levels' channels, finest first.
    pub in_channels: Vec<usize>,

    /// The passes, in order; each reads the one before's levels.
    pub passes: Vec<PyramidPassConfig>,
}

impl PyramidFusionConfig {
    /// Validates the fusion: at least one level and one pass, and each pass's
    /// steps chaining by channels from the levels it reads.
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal), with a
    /// [`ConstraintError`] cause naming the pass.
    pub fn try_validate(&self) -> BunsenResult<()> {
        self.try_out_channels().map(|_| ())
    }

    /// The output levels' channels, finest first; validating as
    /// [`Self::try_validate`].
    ///
    /// # Errors
    ///
    /// As [`Self::try_validate`].
    pub fn try_out_channels(&self) -> BunsenResult<Vec<usize>> {
        if self.in_channels.is_empty() {
            return Err(
                ConstraintError::zero_or_empty("PyramidFusionConfig", "in_channels").into(),
            );
        }
        if self.passes.is_empty() {
            return Err(ConstraintError::zero_or_empty("PyramidFusionConfig", "passes").into());
        }
        let mut channels = self.in_channels.clone();
        for (i, pass) in self.passes.iter().enumerate() {
            channels = pass
                .try_out_channels(&channels)
                .with_context(|| format!("PyramidFusionConfig passes[{i}]"))?;
        }
        Ok(channels)
    }
}

impl PyramidFusionMeta for PyramidFusionConfig {
    fn in_channels(&self) -> Vec<usize> {
        self.in_channels.clone()
    }

    /// # Panics
    ///
    /// When the config does not validate ([`Self::try_out_channels`]).
    fn out_channels(&self) -> Vec<usize> {
        self.try_out_channels()
            .expect("a valid PyramidFusionConfig")
    }
}

impl ModuleInit<PyramidFusion> for PyramidFusionConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<PyramidFusion> {
        let out_channels = self.try_out_channels()?;
        let passes = self
            .passes
            .iter()
            .enumerate()
            .map(|(i, p)| p.try_init(device).with_context(|| format!("passes[{i}]")))
            .collect::<BunsenResult<Vec<_>>>()?;
        Ok(PyramidFusion {
            in_channels: self.in_channels.clone(),
            out_channels,
            passes,
        })
    }
}

/// A feature pyramid's levels (maps of decreasing resolution, finest first)
/// mixed along passes: each pass walks the levels top-down or bottom-up,
/// updating each level from the neighbour it came from
/// ([`PyramidPass`]). It returns as many levels as it reads, each at its
/// input resolution.
///
/// Built by [`PyramidFusionConfig`].
/// Implements [`PyramidFusionMeta`].
#[derive(Module, Debug)]
pub struct PyramidFusion {
    /// The input levels' channels, finest first.
    #[module(skip)]
    pub in_channels: Vec<usize>,

    /// The output levels' channels, finest first.
    #[module(skip)]
    pub out_channels: Vec<usize>,

    /// The passes, in order.
    pub passes: Vec<PyramidPass>,
}

impl PyramidFusionMeta for PyramidFusion {
    fn in_channels(&self) -> Vec<usize> {
        self.in_channels.clone()
    }

    fn out_channels(&self) -> Vec<usize> {
        self.out_channels.clone()
    }
}

impl PyramidFusion {
    /// Applies the passes in order.
    ///
    /// # Arguments
    ///
    /// - `levels`: one `[batch, in_channels[i], height_i, width_i]` map per
    ///   level, finest first; each resample must bring its carried level to its
    ///   neighbour's resolution.
    ///
    /// # Returns
    ///
    /// One `[batch, out_channels[i], height_i, width_i]` map per level,
    /// finest first.
    pub fn forward(
        &self,
        levels: Vec<Tensor<4>>,
    ) -> Vec<Tensor<4>> {
        assert_eq!(
            levels.len(),
            self.in_channels.len(),
            "the fusion takes {} levels",
            self.in_channels.len()
        );
        for (x, &channels) in levels.iter().zip(&self.in_channels) {
            assert_shape_contract!(
                ["batch", "channels", "height", "width"],
                &x.dims(),
                &[("channels", channels)]
            );
        }
        self.passes
            .iter()
            .fold(levels, |levels, pass| pass.forward(levels))
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        nn::{
            BatchNormConfig,
            PaddingConfig2d,
            conv::Conv2dConfig,
        },
        tensor::{
            Distribution,
            Tolerance,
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
            cpu_device,
            seeded_tensor,
        },
    };

    /// A `k x k` conv block at `stride`, padded `k / 2`, with a batch norm
    /// and a `SiLU`.
    fn conv(
        channels: [usize; 2],
        kernel: usize,
        stride: usize,
    ) -> MapSeq2dConfig {
        let pad = kernel / 2;
        MapSeq2dConfig::convs(vec![
            ConvBlock2dConfig::new(
                Conv2dConfig::new(channels, [kernel, kernel])
                    .with_stride([stride, stride])
                    .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                    .with_bias(false),
            )
            .with_norm(Some(BatchNormConfig::new(0).into()))
            .with_act(Some(BunsenActivationConfig::Silu))
            .match_norm_features(),
        ])
    }

    fn up(fuse: [usize; 2]) -> PyramidStepConfig {
        PyramidStepConfig::new(PyramidResampleConfig::Nearest(2), conv(fuse, 1, 1))
    }

    fn down(
        resample: [usize; 2],
        fuse: [usize; 2],
    ) -> PyramidStepConfig {
        PyramidStepConfig::new(
            PyramidResampleConfig::Steps(conv(resample, 3, 2)),
            conv(fuse, 1, 1),
        )
    }

    /// Three levels, 4, 6 and 8 channels: top-down to 5 and 3, then
    /// bottom-up to 7 and 9.
    fn config() -> PyramidFusionConfig {
        PyramidFusionConfig::new(
            vec![4, 6, 8],
            vec![
                PyramidPassConfig::new(
                    PyramidDirection::TopDown,
                    vec![up([8 + 6, 5]), up([5 + 4, 3])],
                ),
                PyramidPassConfig::new(
                    PyramidDirection::BottomUp,
                    vec![down([3, 3], [3 + 5, 7]), down([7, 7], [7 + 8, 9])],
                ),
            ],
        )
    }

    /// A seeded level: `[2, channels, side, 3 · side / 2]`.
    fn level(
        seed: u64,
        channels: usize,
        side: usize,
    ) -> Tensor<4> {
        seeded_tensor::<4>(
            seed,
            [2, channels, side, 3 * side / 2],
            Distribution::Default,
            &cpu_device(),
        )
    }

    #[test]
    fn test_channels() {
        let config = config();
        assert_eq!(config.in_channels(), vec![4, 6, 8]);
        assert_eq!(config.out_channels(), vec![3, 7, 9]);
        let fusion: PyramidFusion = config.init(&cpu_device());
        assert_eq!((fusion.levels(), fusion.out_channels()), (3, vec![3, 7, 9]));
    }

    /// Top-down then bottom-up: the coarsest level passes the first pass,
    /// the finest the second; each other level is
    /// `fuse(cat(resample(carried), level))`.
    #[test]
    #[serial]
    fn test_top_down_then_bottom_up() {
        let fusion: PyramidFusion = config().init(&cpu_device());
        let [a, b, c] = [level(1, 4, 8), level(2, 6, 4), level(3, 8, 2)];

        let td = &fusion.passes[0].steps;
        let m = td[0].fuse.forward(Tensor::cat(
            vec![td[0].resample.forward(c.clone()), b.clone()],
            1,
        ));
        let l0 = td[1].fuse.forward(Tensor::cat(
            vec![td[1].resample.forward(m.clone()), a.clone()],
            1,
        ));
        let bu = &fusion.passes[1].steps;
        let l1 = bu[0]
            .fuse
            .forward(Tensor::cat(vec![bu[0].resample.forward(l0.clone()), m], 1));
        let l2 = bu[1].fuse.forward(Tensor::cat(
            vec![bu[1].resample.forward(l1.clone()), c.clone()],
            1,
        ));

        let out = fusion.forward(vec![a, b, c]);
        assert_eq!(out.len(), 3);
        for (actual, expected) in out.into_iter().zip([l0, l1, l2]) {
            actual
                .into_data()
                .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::default());
        }
    }

    /// A nearest upsample repeats each value over a `factor x factor` block.
    #[test]
    #[serial]
    fn test_nearest_repeats() {
        let device = cpu_device();
        let up: PyramidResample = PyramidResampleConfig::Nearest(2).init(&device);
        let x = level(4, 3, 2);
        let y = up.forward(x.clone());
        assert_eq!(y.dims(), [2, 3, 4, 6]);
        // Each source pixel `(i, j)` of a `2x3` plane fills
        // `(2i..2i+2, 2j..2j+2)` of its `4x6` plane.
        let x = x.into_data().try_to_vec::<f32>().unwrap();
        let y = y.into_data().try_to_vec::<f32>().unwrap();
        for (k, value) in y.iter().enumerate() {
            let (plane, row, col) = (k / 24, (k / 6) % 4, k % 6);
            assert_eq!(*value, x[plane * 6 + (row / 2) * 3 + col / 2], "at {k}");
        }
    }

    /// A pass with the wrong step count, a resample or fuse on the wrong
    /// channels, no levels and no passes are `Illegal`.
    #[test]
    fn test_illegal() {
        let pass = |steps| PyramidPassConfig::new(PyramidDirection::TopDown, steps);
        let fusion = |passes| PyramidFusionConfig::new(vec![4, 6, 8], passes);

        ErrorMatcher::illegal()
            .constraint("PyramidPassConfig", "steps")
            .assert_err(&fusion(vec![pass(vec![up([14, 5])])]).try_validate());
        ErrorMatcher::illegal()
            .constraint("PyramidPassConfig", "steps[1].fuse")
            .assert_err(&fusion(vec![pass(vec![up([14, 5]), up([10, 3])])]).try_validate());
        ErrorMatcher::illegal()
            .constraint("PyramidPassConfig", "steps[0].resample")
            .assert_err(
                &fusion(vec![PyramidPassConfig::new(
                    PyramidDirection::BottomUp,
                    vec![down([5, 5], [9, 7]), down([7, 7], [15, 9])],
                )])
                .try_validate(),
            );
        ErrorMatcher::illegal()
            .constraint("PyramidFusionConfig", "in_channels")
            .assert_err(&PyramidFusionConfig::new(vec![], vec![]).try_validate());
        ErrorMatcher::illegal()
            .constraint("PyramidFusionConfig", "passes")
            .assert_err(&fusion(vec![]).try_validate());
    }
}

/// The fusion held to the reference's, on the seeded toy detector
/// `validation/tools/agpl/gen_yolo_det_toy_fixtures.py` writes.
#[cfg(all(test, feature = "store"))]
mod reference_tests {
    use alloc::{
        format,
        string::String,
        vec,
    };

    use burn::nn::{
        BatchNormConfig,
        PaddingConfig2d,
        conv::Conv2dConfig,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            activation::BunsenActivationConfig,
            conv::ConvBlock2dConfig,
            maps::{
                MapAggregate2dConfig,
                MapAggregateEntryConfig,
                MapResidual2dConfig,
                MapShortcut2dConfig,
                MapStep2dConfig,
            },
        },
        burner::module::{
            Rekey,
            module_param_shapes,
        },
        data::formats::read_pytorch_tensors_under,
        support::testing::{
            ToyFixture,
            assert_io_close,
            performance_device,
            testdata,
        },
    };

    /// A `k x k` conv block at `stride`, padded `k / 2`, batch norm at the
    /// `YOLOv8` detection checkpoints' `1e-3`, `SiLU`.
    fn conv(
        channels: [usize; 2],
        kernel: usize,
        stride: usize,
    ) -> ConvBlock2dConfig {
        let pad = kernel / 2;
        ConvBlock2dConfig::new(
            Conv2dConfig::new(channels, [kernel, kernel])
                .with_stride([stride, stride])
                .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                .with_bias(false),
        )
        .with_norm(Some(BatchNormConfig::new(0).with_epsilon(1e-3).into()))
        .with_act(Some(BunsenActivationConfig::Silu))
        .match_norm_features()
    }

    /// The fusion's aggregation, `in` channels to `out`: halves of `out / 2`
    /// and one pair of `3x3` conv blocks that does not add its input.
    fn aggregation(
        r#in: usize,
        out: usize,
    ) -> MapSeq2dConfig {
        let h = out / 2;
        let pair = MapStep2dConfig::Residual(
            MapResidual2dConfig::new(MapSeq2dConfig::convs(vec![
                conv([h, h], 3, 1),
                conv([h, h], 3, 1),
            ]))
            .with_shortcut(MapShortcut2dConfig::PathOnly),
        );
        MapSeq2dConfig::new(vec![MapStep2dConfig::Aggregate(MapAggregate2dConfig::new(
            MapAggregateEntryConfig::Halves(conv([r#in, 2 * h], 1, 1)),
            MapSeq2dConfig::new(vec![pair]),
            conv([3 * h, out], 1, 1),
        ))])
    }

    /// The toy's fusion: taps of 32, 64 and 128 channels; top-down to 64
    /// and 32, bottom-up to 64 and 128.
    fn toy_fusion() -> PyramidFusionConfig {
        let up = |[r#in, out]: [usize; 2]| {
            PyramidStepConfig::new(PyramidResampleConfig::Nearest(2), aggregation(r#in, out))
        };
        let down = |c: usize, [r#in, out]: [usize; 2]| {
            PyramidStepConfig::new(
                PyramidResampleConfig::Steps(MapSeq2dConfig::convs(vec![conv([c, c], 3, 2)])),
                aggregation(r#in, out),
            )
        };
        PyramidFusionConfig::new(
            vec![32, 64, 128],
            vec![
                PyramidPassConfig::new(
                    PyramidDirection::TopDown,
                    vec![up([128 + 64, 64]), up([64 + 32, 32])],
                ),
                PyramidPassConfig::new(
                    PyramidDirection::BottomUp,
                    vec![down(32, [32 + 64, 64]), down(64, [64 + 128, 128])],
                ),
            ],
        )
    }

    /// The package's conv block (`conv`, `bn`) onto a conv block.
    fn conv_block() -> Rekey {
        Rekey::drop_rest()
            .rename("conv.", "conv.")
            .rename("bn.", "norm.")
    }

    /// The package's split-chain aggregation onto an aggregation step:
    /// `cv1` the entry, `m.{i}` the chain's pairs, `cv2` the fuse.
    fn aggregation_rekey() -> Rekey {
        let pair = Rekey::drop_rest()
            .mount("cv1.", "path.steps.0.", conv_block())
            .mount("cv2.", "path.steps.1.", conv_block());
        Rekey::drop_rest()
            .mount("cv1.", "entry.", conv_block())
            .mount("cv2.", "fuse.", conv_block())
            .mount_indexed("m.", "chain.steps.", pair)
    }

    /// The toy detector's fusion (its layers 12, 15, 16, 18, 19 and 21) on
    /// its backbone's taps is the reference's: its levels.
    #[test]
    #[serial]
    fn test_fusion_is_the_references() {
        let device = performance_device();
        let fixture = ToyFixture::load(testdata!("yolo/toy_v8_det.safetensors"), &device);
        let mut fusion: PyramidFusion = toy_fusion().init(&device);

        let fuse = |layer: usize, pass: usize, step: usize| {
            (
                format!("model.{layer}."),
                format!("passes.{pass}.steps.{step}.fuse.steps.0."),
            )
        };
        let mut rekey = Rekey::drop_rest();
        for (from, to) in [
            fuse(12, 0, 0),
            fuse(15, 0, 1),
            fuse(18, 1, 0),
            fuse(21, 1, 1),
        ] {
            rekey = rekey.mount(from, to, aggregation_rekey());
        }
        for (layer, step) in [(16, 0), (19, 1)] {
            rekey = rekey.mount(
                format!("model.{layer}."),
                format!("passes.1.steps.{step}.resample.steps.0."),
                conv_block(),
            );
        }
        let tensors = read_pytorch_tensors_under(&testdata!("yolo/toy_v8_det.pt"), "model")
            .expect("read the toy detector");
        let loaded = rekey
            .load(&mut fusion, tensors, None)
            .expect("load the reference's weights");
        let mut expected: Vec<String> = module_param_shapes(&fusion)
            .into_iter()
            .map(|p| p.path)
            .collect();
        let mut applied = loaded.applied;
        expected.sort();
        applied.sort();
        assert_eq!(applied, expected, "every fusion parameter loads");

        let taps = (0..3).map(|i| fixture.io(&format!("tap_{i}"))).collect();
        for (i, level) in fusion.forward(taps).into_iter().enumerate() {
            assert_io_close(
                &format!("level {i}"),
                level,
                fixture.io::<4>(&format!("level_{i}")),
            );
        }
    }
}
