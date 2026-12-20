//! `PyramidFusion`: a feature pyramid's levels mixed along passes.

use alloc::{
    borrow::Cow,
    format,
    string::ToString,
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
    tensor::{
        Device,
        module::interpolate,
        ops::InterpolateOptions,
    },
};
use num_rational::Ratio;
// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

use crate::{
    blocks::{
        images::{
            attention::FrameSelfAttention,
            pyramid::assert_pyramid_levels,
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
};

/// [`PyramidFusion`] Meta: the channels of the pyramid it reads and of the
/// one it returns, finest level first.
///
/// Implemented by [`PyramidFusionConfig`] and [`PyramidFusion`].
pub trait PyramidFusionMeta {
    /// The input levels' channels, finest first.
    fn in_channels(&self) -> Vec<usize>;

    /// The output levels' channels, finest first.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, for a config that does not validate
    /// ([`PyramidFusionConfig::try_validate`]).
    fn try_out_channels(&self) -> BunsenResult<Vec<usize>>;

    /// The number of levels, in and out.
    fn levels(&self) -> usize {
        self.in_channels().len()
    }

    /// The window of each frame attention in the fusion
    /// ([`MapSeq2dMeta::frame_windows`]): the laterals', then each pass's
    /// steps' (a step's resample, its carry, its fuse), in order.
    fn frame_windows(&self) -> Vec<usize>;

    /// The frames of one clip the fusion's frame attentions take, when it
    /// has any: the batch it reads is clips of that many maps, clip by
    /// clip.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, when two take other windows.
    fn try_frames(&self) -> BunsenResult<Option<usize>> {
        let windows = self.frame_windows();
        match windows.split_first() {
            None => Ok(None),
            Some((&first, rest)) => match rest.iter().find(|&&w| w != first) {
                None => Ok(Some(first)),
                Some(&other) => Err(ConstraintError::new(
                    "PyramidFusionConfig",
                    "frame attention",
                    Rule::Relation {
                        lhs: ("a frame attention's frames".into(), other.to_string()),
                        op: "==",
                        rhs: ("the first's".into(), first.to_string()),
                    },
                )
                .into()),
            },
        }
    }
}

/// [`PyramidResample`] Meta: the channels a resample takes and returns, and
/// the factor it upsamples by.
///
/// Implemented by [`PyramidResampleConfig`] and [`PyramidResample`].
pub trait PyramidResampleMeta {
    /// The input channels it requires; `None` when it takes any (an
    /// interpolation).
    fn in_channels(&self) -> Option<usize>;

    /// The output channels for `in_channels` input channels.
    fn out_channels_for(
        &self,
        in_channels: usize,
    ) -> usize;

    /// The factor it multiplies the resolution by, `[height, width]`, when it
    /// upsamples exactly: an interpolation by whole factors of at least 1 (a
    /// nearest upsample among them), or a transposed conv whose kernel is its
    /// stride, unpadded and undilated. `None` otherwise (a sequence of steps,
    /// another interpolation or transposed conv, a resize).
    fn upsample_factor(&self) -> Option<[usize; 2]>;

    /// The factor it multiplies a map's stride by, `[height, width]`, when
    /// it has an exact one: an exact upsample's
    /// ([`upsample_factor`](Self::upsample_factor)) reciprocal (`1/2` for
    /// x2), or a sequence of steps' total stride (2 for a stride-2 conv: a
    /// nominal scale, since a padded stride-2 conv takes an odd side `n` to
    /// `(n + 1) / 2`). `None` otherwise (another interpolation or transposed
    /// conv, a resize).
    fn stride_scale(&self) -> Option<[Ratio<usize>; 2]>;

    /// Whose size it resizes to, when it is a resize
    /// ([`PyramidResampleConfig::Resize`]): its output size is that
    /// target's, given at run time. `None` for every other form.
    fn resize_target(&self) -> Option<PyramidResizeTarget>;

    /// Checks it is an exact upsample ([`upsample_factor`](Self::upsample_factor))
    /// that takes `in_channels` input channels, as `owner`'s `field`, and
    /// returns its output channels.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause on `owner.field`: no exact upsample, or one
    /// that requires other input channels.
    fn try_exact_upsample_at(
        &self,
        owner: &'static str,
        field: Cow<'static, str>,
        in_channels: usize,
    ) -> BunsenResult<usize> {
        if self.upsample_factor().is_none() {
            return Err(ConstraintError::custom(
                owner,
                field,
                "an exact upsample: a nearest one, an interpolation by whole factors, or a \
                 transposed conv whose kernel is its stride, unpadded and undilated",
            )
            .into());
        }
        if let Some(required) = self.in_channels()
            && required != in_channels
        {
            return Err(ConstraintError::new(
                owner,
                field,
                Rule::Relation {
                    lhs: ("the channels before it".into(), format!("{in_channels}")),
                    op: "==",
                    rhs: ("in_channels".into(), format!("{required}")),
                },
            )
            .into());
        }
        Ok(self.out_channels_for(in_channels))
    }
}

/// An interpolation's exact upsample factor: a scale factor of whole
/// numbers of at least 1 on each axis, and no output size.
fn interpolate_factor(
    output_size: Option<[usize; 2]>,
    scale_factor: Option<[f32; 2]>,
) -> Option<[usize; 2]> {
    match (output_size, scale_factor) {
        (None, Some(factor)) if factor.iter().all(|&f| f >= 1.0 && f.fract() == 0.0) => {
            Some(factor.map(|f| f as usize))
        }
        _ => None,
    }
}

/// An exact upsample's stride scale: each factor's reciprocal. The factors
/// are whole and at least 1.
fn upsample_stride_scale(factor: [usize; 2]) -> [Ratio<usize>; 2] {
    factor.map(|f| Ratio::new(1, f))
}

/// A transposed conv's exact upsample factor: its stride, when its kernel
/// is its stride, unpadded and undilated, and the stride is above 0.
fn transposed_factor(
    kernel_size: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    padding_out: [usize; 2],
    dilation: [usize; 2],
) -> Option<[usize; 2]> {
    (kernel_size == stride
        && padding == [0, 0]
        && padding_out == [0, 0]
        && dilation == [1, 1]
        && stride.iter().all(|&s| s > 0))
    .then_some(stride)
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
///
/// Implements [`PyramidResampleMeta`].
#[derive(Config, Debug)]
pub enum PyramidResampleConfig {
    /// A sequence of steps: a strided conv block, to resample down.
    Steps(MapSeq2dConfig),

    /// A transposed conv: a learned upsample. Its kernel the size of its
    /// stride, unpadded and undilated, it multiplies the resolution by its
    /// stride exactly.
    Transposed(ConvTranspose2dConfig),

    /// An interpolation by a scale factor (each output side `floor(side ·
    /// factor)`), in any mode and either alignment: a nearest-neighbour
    /// upsample ([`nearest`](Self::nearest)), or a bilinear upsample with
    /// corner alignment, as DPT's fusion's. It sets the factor, not an output
    /// size.
    Interpolate(Interpolate2dConfig),

    /// An interpolation to a size given at run time: the neighbour level's
    /// (19 to 37 rows is no whole factor), or the input image's.
    Resize(PyramidResizeConfig),
}

impl PyramidResampleConfig {
    /// The window of each frame attention in a [`Steps`](Self::Steps)
    /// resample ([`MapSeq2dMeta::frame_windows`]); none for another.
    pub fn frame_windows(&self) -> Vec<usize> {
        match self {
            Self::Steps(steps) => steps.frame_windows(),
            _ => Vec::new(),
        }
    }

    /// A nearest-neighbour upsample by `factor` on both axes: an
    /// [`Interpolate`](Self::Interpolate) in nearest mode, its scale factor
    /// `factor`, unaligned. Each value fills a `factor x factor` block.
    ///
    /// A `factor` of 0 builds no module: `try_init` refuses its zero scale
    /// factor.
    pub fn nearest(factor: usize) -> Self {
        let factor = factor as f32;
        Self::Interpolate(
            Interpolate2dConfig::new()
                .with_scale_factor(Some([factor, factor]))
                .with_mode(InterpolateMode::Nearest),
        )
    }
}

impl PyramidResampleMeta for PyramidResampleConfig {
    fn in_channels(&self) -> Option<usize> {
        match self {
            Self::Interpolate(_) | Self::Resize(_) => None,
            Self::Steps(steps) => MapSeq2dMeta::in_channels(steps),
            Self::Transposed(c) => Some(c.channels[0]),
        }
    }

    fn out_channels_for(
        &self,
        in_channels: usize,
    ) -> usize {
        match self {
            Self::Interpolate(_) | Self::Resize(_) => in_channels,
            Self::Steps(steps) => MapSeq2dMeta::out_channels_for(steps, in_channels),
            Self::Transposed(c) => c.channels[1],
        }
    }

    fn upsample_factor(&self) -> Option<[usize; 2]> {
        match self {
            Self::Interpolate(c) => interpolate_factor(c.output_size, c.scale_factor),
            Self::Steps(_) | Self::Resize(_) => None,
            Self::Transposed(c) => transposed_factor(
                c.kernel_size,
                c.stride,
                c.padding,
                c.padding_out,
                c.dilation,
            ),
        }
    }

    fn stride_scale(&self) -> Option<[Ratio<usize>; 2]> {
        match self {
            Self::Steps(steps) => Some(MapSeq2dMeta::stride(steps).map(Ratio::from)),
            _ => self.upsample_factor().map(upsample_stride_scale),
        }
    }

    fn resize_target(&self) -> Option<PyramidResizeTarget> {
        match self {
            Self::Resize(c) => Some(c.target),
            _ => None,
        }
    }
}

impl ModuleInit<PyramidResample> for PyramidResampleConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<PyramidResample> {
        Ok(match self {
            Self::Steps(steps) => PyramidResample::Steps(steps.try_init(device)?),
            Self::Transposed(c) => PyramidResample::Transposed(c.init(device)),
            Self::Interpolate(c) => {
                let positive = c.scale_factor.is_some_and(|f| f.iter().all(|&f| f > 0.0));
                if c.output_size.is_some() || !positive {
                    return Err(ConstraintError::custom(
                        "PyramidResampleConfig",
                        "Interpolate",
                        "a scale factor above 0 on each axis, and no output size",
                    )
                    .into());
                }
                PyramidResample::Interpolate(c.clone().init())
            }
            Self::Resize(c) => PyramidResample::Resize(c.init()),
        })
    }
}

/// The resample a [`PyramidStep`] applies to the level it carries: to the
/// resolution of the level it merges with.
///
/// Built by [`PyramidResampleConfig`].
/// Implements [`PyramidResampleMeta`].
// A few per fusion: the variants' size gap costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
#[derive(Module, Debug)]
pub enum PyramidResample {
    /// A sequence of steps.
    Steps(MapSeq2d),

    /// A transposed conv.
    Transposed(ConvTranspose2d),

    /// An interpolation by a scale factor: a nearest-neighbour upsample
    /// among them.
    Interpolate(Interpolate2d),

    /// An interpolation to a size given at run time.
    Resize(PyramidResize),
}

impl PyramidResampleMeta for PyramidResample {
    fn in_channels(&self) -> Option<usize> {
        match self {
            Self::Interpolate(_) | Self::Resize(_) => None,
            Self::Steps(steps) => MapSeq2dMeta::in_channels(steps),
            Self::Transposed(conv) => Some(conv.weight.dims()[0]),
        }
    }

    fn out_channels_for(
        &self,
        in_channels: usize,
    ) -> usize {
        match self {
            Self::Interpolate(_) | Self::Resize(_) => in_channels,
            Self::Steps(steps) => MapSeq2dMeta::out_channels_for(steps, in_channels),
            Self::Transposed(conv) => conv.weight.dims()[1] * conv.groups,
        }
    }

    fn upsample_factor(&self) -> Option<[usize; 2]> {
        match self {
            Self::Interpolate(up) => interpolate_factor(up.output_size, up.scale_factor),
            Self::Steps(_) | Self::Resize(_) => None,
            Self::Transposed(c) => transposed_factor(
                c.kernel_size,
                c.stride,
                c.padding,
                c.padding_out,
                c.dilation,
            ),
        }
    }

    fn stride_scale(&self) -> Option<[Ratio<usize>; 2]> {
        match self {
            Self::Steps(steps) => Some(MapSeq2dMeta::stride(steps).map(Ratio::from)),
            _ => self.upsample_factor().map(upsample_stride_scale),
        }
    }

    fn resize_target(&self) -> Option<PyramidResizeTarget> {
        match self {
            Self::Resize(resize) => Some(resize.target),
            _ => None,
        }
    }
}

impl PyramidResample {
    /// The window of each frame attention in a [`Steps`](Self::Steps)
    /// resample ([`MapSeq2dMeta::frame_windows`]); none for another.
    pub fn frame_windows(&self) -> Vec<usize> {
        match self {
            Self::Steps(steps) => steps.frame_windows(),
            _ => Vec::new(),
        }
    }

    /// Resamples `input`, `[batch, channels, height, width]`, by its own
    /// factor or steps.
    ///
    /// # Panics
    ///
    /// For a [`Resize`](Self::Resize), which takes its target's size:
    /// [`forward_to`](Self::forward_to).
    pub fn forward(
        &self,
        input: Tensor<4>,
    ) -> Tensor<4> {
        match self {
            Self::Interpolate(up) => up.forward(input),
            Self::Steps(steps) => steps.forward(input),
            Self::Transposed(conv) => conv.forward(input),
            Self::Resize(_) => panic!("a resize takes its target's size: `forward_to`"),
        }
    }

    /// Resamples `input`, `[batch, channels, height, width]`, for a target
    /// of `size`, `[height, width]`: a [`Resize`](Self::Resize) to `size`;
    /// every other form by its own factor or steps, as
    /// [`forward`](Self::forward), not reading `size`.
    pub fn forward_to(
        &self,
        input: Tensor<4>,
        size: [usize; 2],
    ) -> Tensor<4> {
        self.forward_to_with_frame_attention(input, size, &mut FrameSelfAttention::forward)
    }

    /// [`forward_to`](Self::forward_to), each frame attention in a
    /// [`Steps`](Self::Steps) resample run by `attend`
    /// ([`MapSeq2d::forward_with_frame_attention`]).
    pub fn forward_to_with_frame_attention(
        &self,
        input: Tensor<4>,
        size: [usize; 2],
        attend: &mut FrameAttentionRun<'_>,
    ) -> Tensor<4> {
        match self {
            Self::Resize(resize) => resize.forward(input, size),
            Self::Steps(steps) => steps.forward_with_frame_attention(input, attend),
            _ => self.forward(input),
        }
    }
}

/// Where a [`PyramidResize`] takes its output size from, at run time.
#[derive(Config, Debug, Copy, PartialEq, Eq)]
pub enum PyramidResizeTarget {
    /// The neighbour level's: the level a [`PyramidStep`] merges the
    /// resampled carried level with.
    Neighbour,

    /// The input image's.
    Input,
}

/// [`PyramidResize`] Config.
#[derive(Config, Debug)]
pub struct PyramidResizeConfig {
    /// Whose size it resizes to.
    pub target: PyramidResizeTarget,

    /// The interpolation.
    pub mode: InterpolateMode,
}

impl PyramidResizeConfig {
    /// Builds the resize: it has no parameters, and no rule to check.
    pub fn init(&self) -> PyramidResize {
        PyramidResize {
            target: self.target,
            mode: self.mode.clone(),
        }
    }
}

/// An interpolation to a size given at run time, its target's
/// ([`PyramidResizeTarget`]): DPT's fusion resizes each carried level to
/// its neighbour's size, and its head to the input's.
///
/// Built by [`PyramidResizeConfig`].
#[derive(Module, Debug)]
pub struct PyramidResize {
    /// Whose size it resizes to.
    #[module(skip)]
    pub target: PyramidResizeTarget,

    /// The interpolation.
    #[module(skip)]
    pub mode: InterpolateMode,
}

impl PyramidResize {
    /// Interpolates `input`, `[batch, channels, height, width]`, to `size`,
    /// `[height, width]`: its target's.
    ///
    /// # Returns
    ///
    /// `[batch, channels, size[0], size[1]]`.
    pub fn forward(
        &self,
        input: Tensor<4>,
        size: [usize; 2],
    ) -> Tensor<4> {
        interpolate(
            input,
            InterpolateOptions::new(self.mode.clone().into()).with_output_size(size),
        )
    }
}

/// How a [`PyramidStep`] joins the resampled carried level to its own.
#[derive(Config, Debug, Copy, PartialEq, Eq)]
pub enum PyramidMerge {
    /// Concatenated along the channels, the carried level first: `fuse`
    /// takes the sum of their channels.
    Concat,

    /// Added: the two must have the same channels, which `fuse` takes. A
    /// feature pyramid network's top-down sum.
    Add,
}

/// [`PyramidStep`] Config: one level's update in a pass,
/// `fuse(merge(carry(resample(carried)), level))`.
#[derive(Config, Debug)]
pub struct PyramidStepConfig {
    /// The resample of the carried level, to this level's resolution.
    pub resample: PyramidResampleConfig,

    /// The steps over the merge of the resampled carried level and this
    /// level.
    pub fuse: MapSeq2dConfig,

    /// How the two join.
    #[config(default = "PyramidMerge::Concat")]
    pub merge: PyramidMerge,

    /// Steps over the resampled carried level before the merge, at this
    /// level's resolution (stride 1); none when `None`.
    #[config(default = "None")]
    pub carry: Option<MapSeq2dConfig>,
}

impl PyramidStepConfig {
    /// The window of each frame attention in the step: its resample's, its
    /// carry's, then its fuse's.
    pub fn frame_windows(&self) -> Vec<usize> {
        let mut out = self.resample.frame_windows();
        if let Some(carry) = &self.carry {
            out.extend(carry.frame_windows());
        }
        out.extend(self.fuse.frame_windows());
        out
    }
}

impl ModuleInit<PyramidStep> for PyramidStepConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<PyramidStep> {
        Ok(PyramidStep {
            resample: self.resample.try_init(device).context("resample")?,
            carry: self
                .carry
                .as_ref()
                .map(|carry| carry.try_init(device).context("carry"))
                .transpose()?,
            fuse: self.fuse.try_init(device).context("fuse")?,
            merge: self.merge,
        })
    }
}

/// One level's update in a [`PyramidPass`]: the carried level resampled,
/// run through its carry steps when it has any, merged with this level
/// (concatenated before it, or added), and fused.
///
/// Built by [`PyramidStepConfig`].
#[derive(Module, Debug)]
pub struct PyramidStep {
    /// The resample of the carried level.
    pub resample: PyramidResample,

    /// The steps over the resampled carried level, before the merge.
    pub carry: Option<MapSeq2d>,

    /// The steps over the merge.
    pub fuse: MapSeq2d,

    /// How the two join.
    #[module(skip)]
    pub merge: PyramidMerge,
}

impl PyramidStep {
    /// The window of each frame attention in the step: its resample's, its
    /// carry's, then its fuse's.
    pub fn frame_windows(&self) -> Vec<usize> {
        let mut out = self.resample.frame_windows();
        if let Some(carry) = &self.carry {
            out.extend(carry.frame_windows());
        }
        out.extend(self.fuse.frame_windows());
        out
    }

    /// `fuse(merge(carry(resample(carried)), level))`, `carry` the identity
    /// when the step has no carry steps.
    ///
    /// # Arguments
    ///
    /// - `carried`: the neighbouring level's result, `[batch, carried_channels,
    ///   h, w]`.
    /// - `level`: this level, `[batch, channels, height, width]`; the resampled
    ///   carried level must have its resolution (a
    ///   [`Resize`](PyramidResample::Resize) takes it), and after the carry
    ///   steps, for an [`Add`](PyramidMerge::Add), its channels.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, height, width]`.
    pub fn forward(
        &self,
        carried: Tensor<4>,
        level: Tensor<4>,
    ) -> Tensor<4> {
        self.forward_with_frame_attention(carried, level, &mut FrameSelfAttention::forward)
    }

    /// [`forward`](Self::forward), each frame attention in the step run by
    /// `attend`, in forward order: its resample's, its carry's, its fuse's
    /// ([`MapSeq2d::forward_with_frame_attention`]).
    pub fn forward_with_frame_attention(
        &self,
        carried: Tensor<4>,
        level: Tensor<4>,
        attend: &mut FrameAttentionRun<'_>,
    ) -> Tensor<4> {
        let [_, _, height, width] = level.dims();
        let carried =
            self.resample
                .forward_to_with_frame_attention(carried, [height, width], attend);
        let carried = match &self.carry {
            Some(carry) => carry.forward_with_frame_attention(carried, attend),
            None => carried,
        };
        #[cfg(any(debug_assertions, test))]
        {
            let [batch, height, width] = crate::contracts::unpack_shape_contract!(
                ["batch", "channels", "height", "width"],
                &level.dims(),
                &["batch", "height", "width"]
            );
            crate::contracts::assert_shape_contract!(
                ["batch", "channels", "height", "width"],
                &carried.dims(),
                &[("batch", batch), ("height", height), ("width", width)]
            );
        }
        self.fuse.forward_with_frame_attention(
            match self.merge {
                PyramidMerge::Concat => Tensor::cat(vec![carried, level], 1),
                PyramidMerge::Add => carried + level,
            },
            attend,
        )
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
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause: a step count other than one less than the
    /// levels, a resample's steps that do not take the carried level's
    /// channels, a resize to the input's size, carry steps that do not take
    /// the resampled level's channels or do not keep its resolution, an
    /// [`Add`](PyramidMerge::Add) of unequal channels, or a fuse that does
    /// not take the merge's.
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
            let resampled = match &step.resample {
                PyramidResampleConfig::Steps(steps) => steps.try_out_channels_at(
                    "PyramidPassConfig",
                    format!("steps[{index}].resample").into(),
                    carried,
                )?,
                resample => {
                    if resample.resize_target() == Some(PyramidResizeTarget::Input) {
                        return Err(ConstraintError::custom(
                            "PyramidPassConfig",
                            format!("steps[{index}].resample"),
                            "a step's resample meets the level it merges with: a resize to \
                             the neighbour level's size, not the input's",
                        )
                        .into());
                    }
                    if let Some(required) = resample.in_channels()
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
                    resample.out_channels_for(carried)
                }
            };
            let resampled = match &step.carry {
                Some(carry) => carry.try_resident_at(
                    "PyramidPassConfig",
                    format!("steps[{index}].carry").into(),
                    resampled,
                )?,
                None => resampled,
            };
            let merged = match step.merge {
                PyramidMerge::Concat => resampled + in_channels[level],
                PyramidMerge::Add if resampled == in_channels[level] => resampled,
                PyramidMerge::Add => {
                    return Err(ConstraintError::new(
                        "PyramidPassConfig",
                        format!("steps[{index}].merge"),
                        Rule::Relation {
                            lhs: (
                                "the resampled carried level's channels".into(),
                                format!("{resampled}"),
                            ),
                            op: "==",
                            rhs: ("the level's".into(), format!("{}", in_channels[level])),
                        },
                    )
                    .into());
                }
            };
            out[level] = step.fuse.try_out_channels_at(
                "PyramidPassConfig",
                format!("steps[{index}].fuse").into(),
                merged,
            )?;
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
/// from passes through; each later level becomes its step's
/// `fuse(merge(carry(resample(carried)), level))`, where `carried` is the
/// neighbouring level's result.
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
        self.forward_with_frame_attention(levels, &mut FrameSelfAttention::forward)
    }

    /// [`forward`](Self::forward), each frame attention in the steps run by
    /// `attend`, step by step in the walk's order
    /// ([`PyramidStep::forward_with_frame_attention`]).
    pub fn forward_with_frame_attention(
        &self,
        levels: Vec<Tensor<4>>,
        attend: &mut FrameAttentionRun<'_>,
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
            out[level] = Some(step.forward_with_frame_attention(carried, this, attend));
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

    /// Each level's own steps before the passes (a feature pyramid network's
    /// lateral convs), finest first, at its resolution; none when empty.
    #[config(default = "Vec::new()")]
    pub laterals: Vec<MapSeq2dConfig>,
}

impl PyramidFusionConfig {
    /// Validates the fusion: at least one level and one pass; no laterals or
    /// one per level, each taking its level's channels and keeping its
    /// resolution (stride 1); each pass's steps chaining by channels from
    /// the levels it reads; and its frame attentions, if any, taking one
    /// window ([`PyramidFusionMeta::try_frames`]).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause naming the pass, or the frame attention.
    pub fn try_validate(&self) -> BunsenResult<()> {
        self.try_out_channels()?;
        self.try_frames()?;
        Ok(())
    }
}

impl PyramidFusionMeta for PyramidFusionConfig {
    fn in_channels(&self) -> Vec<usize> {
        self.in_channels.clone()
    }

    fn frame_windows(&self) -> Vec<usize> {
        self.laterals
            .iter()
            .flat_map(|l| l.frame_windows())
            .chain(
                self.passes
                    .iter()
                    .flat_map(|p| p.steps.iter().flat_map(|s| s.frame_windows())),
            )
            .collect()
    }

    fn try_out_channels(&self) -> BunsenResult<Vec<usize>> {
        if self.in_channels.is_empty() {
            return Err(
                ConstraintError::zero_or_empty("PyramidFusionConfig", "in_channels").into(),
            );
        }
        if self.passes.is_empty() {
            return Err(ConstraintError::zero_or_empty("PyramidFusionConfig", "passes").into());
        }
        let mut channels = self.in_channels.clone();
        if !self.laterals.is_empty() {
            if self.laterals.len() != channels.len() {
                return Err(ConstraintError::new(
                    "PyramidFusionConfig",
                    "laterals",
                    Rule::Relation {
                        lhs: ("laterals".into(), format!("{}", self.laterals.len())),
                        op: "==",
                        rhs: ("levels".into(), format!("{}", channels.len())),
                    },
                )
                .into());
            }
            for (i, (lateral, channels)) in self.laterals.iter().zip(&mut channels).enumerate() {
                *channels = lateral.try_resident_at(
                    "PyramidFusionConfig",
                    format!("laterals[{i}]").into(),
                    *channels,
                )?;
            }
        }
        for (i, pass) in self.passes.iter().enumerate() {
            channels = pass
                .try_out_channels(&channels)
                .with_context(|| format!("PyramidFusionConfig passes[{i}]"))?;
        }
        Ok(channels)
    }
}

impl ModuleInit<PyramidFusion> for PyramidFusionConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<PyramidFusion> {
        let out_channels = self.try_out_channels()?;
        self.try_frames()?;
        let laterals = self
            .laterals
            .iter()
            .enumerate()
            .map(|(i, l)| l.try_init(device).with_context(|| format!("laterals[{i}]")))
            .collect::<BunsenResult<Vec<_>>>()?;
        let passes = self
            .passes
            .iter()
            .enumerate()
            .map(|(i, p)| p.try_init(device).with_context(|| format!("passes[{i}]")))
            .collect::<BunsenResult<Vec<_>>>()?;
        Ok(PyramidFusion {
            in_channels: self.in_channels.clone(),
            out_channels,
            laterals,
            passes,
        })
    }
}

/// A feature pyramid's levels (maps of decreasing resolution, finest first)
/// mixed along passes, after any per-level laterals: each pass walks the
/// levels top-down or bottom-up, updating each level from the neighbour it
/// came from ([`PyramidPass`]). It returns as many levels as it reads, each
/// at its input resolution.
///
/// Built by [`PyramidFusionConfig`].
/// Implements [`PyramidFusionMeta`].
///
/// ## Architecture
#[doc = architecture_doc!("pyramid_fusion/summary")]
///
/// See [Pyramid Fusion][mp:pyramid_fusion] for the rest: levels and
/// laterals, the top-down and bottom-up passes, merges, fuses and resamples,
/// and FPN, PAN, YOLO's neck and DPT's refine as pass lists.
///
/// [mp:pyramid_fusion]: https://zspacelabs.ai/bunsen/book/modelopedia/d-pyramid.html
#[derive(Module, Debug)]
pub struct PyramidFusion {
    /// The input levels' channels, finest first.
    #[module(skip)]
    pub in_channels: Vec<usize>,

    /// The output levels' channels, finest first.
    #[module(skip)]
    pub out_channels: Vec<usize>,

    /// Each level's own steps before the passes; none when empty.
    pub laterals: Vec<MapSeq2d>,

    /// The passes, in order.
    pub passes: Vec<PyramidPass>,
}

impl PyramidFusionMeta for PyramidFusion {
    fn in_channels(&self) -> Vec<usize> {
        self.in_channels.clone()
    }

    fn frame_windows(&self) -> Vec<usize> {
        self.laterals
            .iter()
            .flat_map(|l| l.frame_windows())
            .chain(
                self.passes
                    .iter()
                    .flat_map(|p| p.steps.iter().flat_map(|s| s.frame_windows())),
            )
            .collect()
    }

    fn try_out_channels(&self) -> BunsenResult<Vec<usize>> {
        Ok(self.out_channels.clone())
    }
}

impl PyramidFusion {
    /// Applies the laterals, then the passes in order.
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
        self.forward_with_frame_attention(levels, &mut FrameSelfAttention::forward)
    }

    /// [`forward`](Self::forward), each frame attention in the fusion run by
    /// `attend`, in forward order: the laterals', finest level first, then
    /// each pass's steps', in the walk's order: the order of
    /// [`frame_windows`](PyramidFusionMeta::frame_windows).
    ///
    /// # Arguments
    ///
    /// - `levels`: as [`forward`](Self::forward)'s.
    /// - `attend`: runs each frame attention on its input.
    ///
    /// # Returns
    ///
    /// As [`forward`](Self::forward).
    pub fn forward_with_frame_attention(
        &self,
        levels: Vec<Tensor<4>>,
        attend: &mut FrameAttentionRun<'_>,
    ) -> Vec<Tensor<4>> {
        assert_pyramid_levels("PyramidFusion", &levels, &self.in_channels);
        let levels = if self.laterals.is_empty() {
            levels
        } else {
            levels
                .into_iter()
                .zip(&self.laterals)
                .map(|(x, lateral)| lateral.forward_with_frame_attention(x, attend))
                .collect()
        };
        self.passes.iter().fold(levels, |levels, pass| {
            pass.forward_with_frame_attention(levels, attend)
        })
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
            DType,
            Distribution,
        },
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            activation::BunsenActivationConfig,
            conv::ConvBlock2dConfig,
            images::{
                attention::FrameSelfAttentionConfig,
                models::dense_prediction::testing::{
                    dpt_fusion_reference,
                    toy_dpt_fusion,
                },
            },
            maps::{
                MapResidual2dConfig,
                MapStep2dConfig,
            },
        },
        burner::module::DTypeMapper,
        errors::testing::ErrorMatcher,
        support::testing::{
            REORDER,
            ROUNDING,
            assert_meta,
            assert_tensors_close,
            cpu_device,
            expect_variant,
            guarded_performance_device,
            seeded_tensor,
            tensor_to_vec_as,
            torch_bilinear_resize,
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
        PyramidStepConfig::new(PyramidResampleConfig::nearest(2), conv(fuse, 1, 1))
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
        assert_eq!(config.try_out_channels().unwrap(), vec![3, 7, 9]);
        let fusion: PyramidFusion = config.init(&cpu_device());
        assert_eq!(
            (fusion.levels(), fusion.try_out_channels().unwrap()),
            (3, vec![3, 7, 9])
        );
    }

    /// Each resample kind's config and module answer the meta alike: a
    /// nearest upsample and an interpolation take any channels, a sequence
    /// of steps and a transposed conv their own; the exact upsamples state
    /// their factor, and scale a stride by its reciprocal; a sequence of
    /// steps scales it by its stride.
    #[test]
    #[serial]
    fn test_resample_meta() {
        let device = cpu_device();
        let half = Ratio::new(1, 2);
        let cases = [
            (
                PyramidResampleConfig::nearest(2),
                None,
                5,
                Some([2, 2]),
                Some([half; 2]),
            ),
            (
                PyramidResampleConfig::Interpolate(
                    Interpolate2dConfig::new().with_scale_factor(Some([3.0, 2.0])),
                ),
                None,
                5,
                Some([3, 2]),
                Some([Ratio::new(1, 3), half]),
            ),
            (
                PyramidResampleConfig::Interpolate(
                    Interpolate2dConfig::new().with_scale_factor(Some([1.5, 2.0])),
                ),
                None,
                5,
                None,
                None,
            ),
            (
                PyramidResampleConfig::Steps(conv([5, 7], 3, 2)),
                Some(5),
                7,
                None,
                Some([Ratio::from(2); 2]),
            ),
            (
                PyramidResampleConfig::Transposed(
                    ConvTranspose2dConfig::new([5, 6], [2, 2]).with_stride([2, 2]),
                ),
                Some(5),
                6,
                Some([2, 2]),
                Some([half; 2]),
            ),
            (
                PyramidResampleConfig::Transposed(
                    ConvTranspose2dConfig::new([5, 6], [4, 4])
                        .with_stride([2, 2])
                        .with_padding([1, 1]),
                ),
                Some(5),
                6,
                None,
                None,
            ),
        ];
        for (config, in_channels, out_channels, upsample_factor, stride_scale) in cases {
            let module: PyramidResample = config.init(&device);
            assert_meta!([config, module] => {
                in_channels: in_channels,
                upsample_factor: upsample_factor,
                stride_scale: stride_scale,
            });
            assert_eq!(config.out_channels_for(5), out_channels, "{config:?}");
            assert_eq!(module.out_channels_for(5), out_channels, "{config:?}");
        }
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
            assert_tensors_close(&actual, &expected, ROUNDING);
        }
    }

    /// A nearest upsample repeats each value over a `factor x factor` block.
    #[test]
    #[serial]
    fn test_nearest_repeats() {
        let device = cpu_device();
        let up: PyramidResample = PyramidResampleConfig::nearest(2).init(&device);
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

    /// A nearest upsample is an unaligned nearest interpolation by its factor
    /// on both axes; a factor of 0 builds no module.
    #[test]
    fn test_nearest_is_a_nearest_interpolation() {
        expect_variant!(
            let PyramidResampleConfig::Interpolate(up) = PyramidResampleConfig::nearest(3),
            "an interpolation",
        );
        assert!(matches!(up.mode, InterpolateMode::Nearest), "{up:?}");
        assert_eq!((up.scale_factor, up.output_size), (Some([3.0, 3.0]), None));
        ErrorMatcher::constraint()
            .constraint_on("PyramidResampleConfig", "Interpolate")
            .assert_err(&PyramidResampleConfig::nearest(0).try_init(&cpu_device()));
    }

    /// A bilinear interpolation by 2, corner-aligned.
    fn bilinear_corners() -> PyramidResampleConfig {
        PyramidResampleConfig::Interpolate(
            Interpolate2dConfig::new()
                .with_scale_factor(Some([2.0, 2.0]))
                .with_mode(InterpolateMode::Linear {
                    coordinate_transform: burn::tensor::ops::CoordinateTransformMode::AlignCorners,
                }),
        )
    }

    /// A corner-aligned bilinear upsample is torch's: each plane as
    /// `interpolate(align_corners=True)` resizes it.
    #[test]
    #[serial]
    fn test_interpolate_corner_aligned() {
        let config = bilinear_corners();
        assert_eq!(config.upsample_factor(), Some([2, 2]));
        assert_eq!(
            (config.in_channels(), config.out_channels_for(3)),
            (None, 3)
        );
        let up: PyramidResample = config.init(&cpu_device());
        let x = level(4, 3, 4);
        let y = up.forward(x.clone());
        assert_eq!(y.dims(), [2, 3, 8, 12]);
        let x = tensor_to_vec_as::<f32, 4>(&x);
        let y = tensor_to_vec_as::<f32, 4>(&y);
        for (plane, (x, y)) in x.chunks(24).zip(y.chunks(96)).enumerate() {
            let want = torch_bilinear_resize(x, [4, 6], [8, 12], true);
            for (k, (a, e)) in y.iter().zip(&want).enumerate() {
                assert!((a - e).abs() < 1e-5, "plane {plane}, {k}: {a} vs {e}");
            }
        }
    }

    /// A bilinear resize to `target`'s size.
    fn resize(
        target: PyramidResizeTarget,
        align_corners: bool,
    ) -> PyramidResampleConfig {
        PyramidResampleConfig::Resize(PyramidResizeConfig::new(
            target,
            InterpolateMode::Linear {
                coordinate_transform: if align_corners {
                    burn::tensor::ops::CoordinateTransformMode::AlignCorners
                } else {
                    burn::tensor::ops::CoordinateTransformMode::HalfPixel
                },
            },
        ))
    }

    /// `x` interpolated bilinearly to `size`, directly.
    fn interpolated(
        x: Tensor<4>,
        size: [usize; 2],
        align_corners: bool,
    ) -> Tensor<4> {
        interpolate(
            x,
            InterpolateOptions::new(
                InterpolateMode::Linear {
                    coordinate_transform: if align_corners {
                        burn::tensor::ops::CoordinateTransformMode::AlignCorners
                    } else {
                        burn::tensor::ops::CoordinateTransformMode::HalfPixel
                    },
                }
                .into(),
            )
            .with_output_size(size),
        )
    }

    /// A resize takes any channels and keeps them, has no fixed factor, and
    /// names its target; its config and module agree. It is no exact
    /// upsample (a map head's collapse step's resample).
    #[test]
    fn test_resize_meta() {
        for target in [PyramidResizeTarget::Neighbour, PyramidResizeTarget::Input] {
            let config = resize(target, true);
            let module: PyramidResample = config.init(&cpu_device());
            assert_meta!([config, module] => {
                in_channels: None,
                upsample_factor: None,
                stride_scale: None,
                resize_target: Some(target),
            });
            assert_eq!(config.out_channels_for(5), 5);
            assert_eq!(module.out_channels_for(5), 5);
            ErrorMatcher::constraint()
                .constraint_on("PyramidMapHeadConfig", "collapse[0].resample")
                .assert_err(&config.try_exact_upsample_at(
                    "PyramidMapHeadConfig",
                    "collapse[0].resample".into(),
                    5,
                ));
        }
        assert_eq!(PyramidResampleConfig::nearest(2).resize_target(), None);
    }

    /// A step that resizes to its neighbour takes the level's size, at no
    /// whole factor (a 4x5 level to 7x9, a 2x3 to 4x5): the pass is
    /// `fuse(interpolate(carried, size of level) + level)`, a direct
    /// corner-aligned bilinear interpolation, torch's.
    #[test]
    #[serial]
    fn test_resize_to_the_neighbour() {
        let device = cpu_device();
        let step = || {
            PyramidStepConfig::new(
                resize(PyramidResizeTarget::Neighbour, true),
                conv([4, 4], 3, 1),
            )
            .with_merge(PyramidMerge::Add)
        };
        let fusion: PyramidFusion = PyramidFusionConfig::new(
            vec![4, 4, 4],
            vec![PyramidPassConfig::new(
                PyramidDirection::TopDown,
                vec![step(), step()],
            )],
        )
        .init(&device);
        let level = |seed, [h, w]: [usize; 2]| {
            seeded_tensor::<4>(seed, [2, 4, h, w], Distribution::Default, &device)
        };
        let [a, b, c] = [level(1, [7, 9]), level(2, [4, 5]), level(3, [2, 3])];

        let td = &fusion.passes[0].steps;
        let up = interpolated(c.clone(), [4, 5], true);
        let l1 = td[0].fuse.forward(up.clone() + b.clone());
        let l0 = td[1]
            .fuse
            .forward(interpolated(l1.clone(), [7, 9], true) + a.clone());
        let out = fusion.forward(vec![a, b, c.clone()]);
        for (actual, expected) in out.into_iter().zip([l0, l1, c.clone()]) {
            assert_tensors_close(&actual, &expected, ROUNDING);
        }

        let c = tensor_to_vec_as::<f32, 4>(&c);
        let up = tensor_to_vec_as::<f32, 4>(&up);
        for (plane, (c, up)) in c.chunks(6).zip(up.chunks(20)).enumerate() {
            let want = torch_bilinear_resize(c, [2, 3], [4, 5], true);
            for (k, (a, e)) in up.iter().zip(&want).enumerate() {
                assert!((a - e).abs() < 1e-5, "plane {plane}, {k}: {a} vs {e}");
            }
        }
    }

    /// A resize to the input takes the size given at run time (8x12 to
    /// 14x21, x1.75): a direct half-pixel bilinear interpolation to it.
    #[test]
    #[serial]
    fn test_resize_to_the_input() {
        let device = cpu_device();
        let resize: PyramidResample = resize(PyramidResizeTarget::Input, false).init(&device);
        let input = seeded_tensor::<4>(5, [2, 3, 14, 21], Distribution::Default, &device);
        let map = level(6, 3, 8);
        let [_, _, h, w] = input.dims();
        let y = resize.forward_to(map.clone(), [h, w]);
        assert_eq!(y.dims(), [2, 3, 14, 21]);
        assert_tensors_close(&y, &interpolated(map, [14, 21], false), ROUNDING);
    }

    /// A fixed resample's `forward_to` is its `forward`: it reads no size.
    #[test]
    #[serial]
    fn test_forward_to_a_fixed_resample() {
        let up: PyramidResample = PyramidResampleConfig::nearest(2).init(&cpu_device());
        let x = level(7, 3, 2);
        assert_tensors_close(&up.forward_to(x.clone(), [9, 9]), &up.forward(x), ROUNDING);
    }

    /// A resize has no size of its own: `forward` refuses it.
    #[test]
    #[should_panic(expected = "forward_to")]
    fn test_resize_forward_needs_a_size() {
        let resize: PyramidResample =
            resize(PyramidResizeTarget::Neighbour, true).init(&cpu_device());
        let _ = resize.forward(level(8, 3, 2));
    }

    /// A pass step's resize to the input's size is `Constraint`: a step
    /// meets the level it merges with.
    #[test]
    fn test_illegal_resize_to_the_input_in_a_step() {
        let step = |target| {
            PyramidStepConfig::new(resize(target, true), conv([4, 4], 1, 1))
                .with_merge(PyramidMerge::Add)
        };
        let fusion = |target| {
            PyramidFusionConfig::new(
                vec![4, 4],
                vec![PyramidPassConfig::new(
                    PyramidDirection::TopDown,
                    vec![step(target)],
                )],
            )
        };
        fusion(PyramidResizeTarget::Neighbour)
            .try_validate()
            .unwrap();
        ErrorMatcher::constraint()
            .constraint_on("PyramidPassConfig", "steps[0].resample")
            .message_contains("not the input's")
            .assert_err(&fusion(PyramidResizeTarget::Input).try_validate());
    }

    /// Laterals, then a top-down pass that adds: a feature pyramid network.
    /// Each level is first its lateral's; the coarsest passes the pass; each
    /// finer one is `fuse(resample(carried) + lateral(level))`.
    #[test]
    #[serial]
    fn test_laterals_and_add() {
        let step = || {
            PyramidStepConfig::new(bilinear_corners(), conv([5, 5], 3, 1))
                .with_merge(PyramidMerge::Add)
        };
        let config = PyramidFusionConfig::new(
            vec![4, 6, 8],
            vec![PyramidPassConfig::new(
                PyramidDirection::TopDown,
                vec![step(), step()],
            )],
        )
        .with_laterals(vec![
            conv([4, 5], 1, 1),
            conv([6, 5], 1, 1),
            conv([8, 5], 1, 1),
        ]);
        assert_eq!(config.try_out_channels().unwrap(), vec![5, 5, 5]);
        let fusion: PyramidFusion = config.init(&cpu_device());
        let [a, b, c] = [level(1, 4, 8), level(2, 6, 4), level(3, 8, 2)];

        let lat = &fusion.laterals;
        let td = &fusion.passes[0].steps;
        let l2 = lat[2].forward(c.clone());
        let l1 = td[0]
            .fuse
            .forward(td[0].resample.forward(l2.clone()) + lat[1].forward(b.clone()));
        let l0 = td[1]
            .fuse
            .forward(td[1].resample.forward(l1.clone()) + lat[0].forward(a.clone()));

        let out = fusion.forward(vec![a, b, c]);
        for (actual, expected) in out.into_iter().zip([l0, l1, l2]) {
            assert_tensors_close(&actual, &expected, ROUNDING);
        }
    }

    /// The fusion's frame windows are its frame attentions', the laterals'
    /// then the steps' (a carry's, a residual's path's); one window is its
    /// frames, and two windows are refused, at validation and at init.
    #[test]
    fn test_frame_windows() {
        let attention = |frames: usize| {
            MapStep2dConfig::FrameAttention(FrameSelfAttentionConfig::new(32, 4, frames))
        };
        let fusion = |carried: usize| {
            PyramidFusionConfig::new(
                vec![32, 32],
                vec![PyramidPassConfig::new(
                    PyramidDirection::TopDown,
                    vec![
                        PyramidStepConfig::new(
                            bilinear_corners(),
                            MapSeq2dConfig::new(vec![MapStep2dConfig::Residual(
                                MapResidual2dConfig::new(MapSeq2dConfig::new(vec![attention(
                                    carried,
                                )])),
                            )]),
                        )
                        .with_merge(PyramidMerge::Add)
                        .with_carry(Some(MapSeq2dConfig::new(vec![attention(carried)]))),
                    ],
                )],
            )
            .with_laterals(vec![
                MapSeq2dConfig::new(vec![attention(4)]),
                MapSeq2dConfig::new(vec![MapStep2dConfig::Act(BunsenActivationConfig::Relu)]),
            ])
        };
        assert_eq!(fusion(4).frame_windows(), [4, 4, 4]);
        assert_eq!(fusion(4).try_frames().unwrap(), Some(4));
        fusion(4).try_validate().unwrap();
        let built: PyramidFusion = fusion(4).init(&cpu_device());
        assert_eq!(built.frame_windows(), [4, 4, 4]);
        assert_eq!(built.try_frames().unwrap(), Some(4));
        assert_eq!(config().try_frames().unwrap(), None);

        ErrorMatcher::constraint()
            .constraint_on("PyramidFusionConfig", "frame attention")
            .assert_err(&fusion(5).try_validate());
        ErrorMatcher::constraint()
            .constraint_on("PyramidFusionConfig", "frame attention")
            .assert_err(&fusion(5).try_init(&cpu_device()).map(|_| ()));
    }

    /// Laterals of the wrong count, channels or stride, an add of unequal
    /// channels, and an interpolation by an output size or no factor are
    /// `Constraint`.
    #[test]
    fn test_illegal_laterals_and_merges() {
        let pass = |merge| {
            PyramidPassConfig::new(
                PyramidDirection::TopDown,
                vec![
                    PyramidStepConfig::new(bilinear_corners(), conv([5, 5], 1, 1))
                        .with_merge(merge),
                    PyramidStepConfig::new(bilinear_corners(), conv([5, 5], 1, 1))
                        .with_merge(merge),
                ],
            )
        };
        let fusion = |laterals| {
            PyramidFusionConfig::new(vec![4, 6, 8], vec![pass(PyramidMerge::Add)])
                .with_laterals(laterals)
        };
        let to5 = |c: usize| conv([c, 5], 1, 1);

        ErrorMatcher::constraint()
            .constraint_on("PyramidFusionConfig", "laterals")
            .assert_err(&fusion(vec![to5(4), to5(6)]).try_validate());
        ErrorMatcher::constraint()
            .constraint_on("PyramidFusionConfig", "laterals[1]")
            .assert_err(&fusion(vec![to5(4), to5(7), to5(8)]).try_validate());
        ErrorMatcher::constraint()
            .constraint_on("PyramidFusionConfig", "laterals[2]")
            .assert_err(&fusion(vec![to5(4), to5(6), conv([8, 5], 3, 2)]).try_validate());
        ErrorMatcher::constraint()
            .constraint_on("PyramidPassConfig", "steps[0].merge")
            .assert_err(
                &PyramidFusionConfig::new(vec![4, 6, 8], vec![pass(PyramidMerge::Add)])
                    .try_validate(),
            );

        let sized = PyramidResampleConfig::Interpolate(
            Interpolate2dConfig::new().with_output_size(Some([4, 4])),
        );
        assert_eq!(sized.upsample_factor(), None);
        ErrorMatcher::constraint()
            .constraint_on("PyramidResampleConfig", "Interpolate")
            .assert_err(&ModuleInit::<PyramidResample>::try_init(
                &sized,
                &cpu_device(),
            ));
        let unset = PyramidResampleConfig::Interpolate(Interpolate2dConfig::new());
        ErrorMatcher::constraint()
            .constraint_on("PyramidResampleConfig", "Interpolate")
            .assert_err(&ModuleInit::<PyramidResample>::try_init(
                &unset,
                &cpu_device(),
            ));
    }

    /// A pass with the wrong step count, a resample or fuse on the wrong
    /// channels, no levels and no passes are `Constraint`.
    #[test]
    fn test_illegal() {
        let pass = |steps| PyramidPassConfig::new(PyramidDirection::TopDown, steps);
        let fusion = |passes| PyramidFusionConfig::new(vec![4, 6, 8], passes);

        ErrorMatcher::constraint()
            .constraint_on("PyramidPassConfig", "steps")
            .assert_err(&fusion(vec![pass(vec![up([14, 5])])]).try_validate());
        ErrorMatcher::constraint()
            .constraint_on("PyramidPassConfig", "steps[1].fuse")
            .assert_err(&fusion(vec![pass(vec![up([14, 5]), up([10, 3])])]).try_validate());
        ErrorMatcher::constraint()
            .constraint_on("PyramidPassConfig", "steps[0].resample")
            .assert_err(
                &fusion(vec![PyramidPassConfig::new(
                    PyramidDirection::BottomUp,
                    vec![down([5, 5], [9, 7]), down([7, 7], [15, 9])],
                )])
                .try_validate(),
            );
        ErrorMatcher::constraint()
            .constraint_on("PyramidFusionConfig", "in_channels")
            .assert_err(&PyramidFusionConfig::new(vec![], vec![]).try_validate());
        ErrorMatcher::constraint()
            .constraint_on("PyramidFusionConfig", "passes")
            .assert_err(&fusion(vec![]).try_validate());
    }

    /// A step's carry steps run on the resampled carried level, before the
    /// merge: `fuse(carry(resize(carried)) + level)`. Its channels are the
    /// merge's.
    #[test]
    #[serial]
    fn test_carry_after_the_resample() {
        let device = cpu_device();
        let config = PyramidFusionConfig::new(
            vec![4, 6],
            vec![PyramidPassConfig::new(
                PyramidDirection::TopDown,
                vec![
                    PyramidStepConfig::new(
                        resize(PyramidResizeTarget::Neighbour, true),
                        conv([4, 5], 3, 1),
                    )
                    .with_carry(Some(conv([6, 4], 1, 1)))
                    .with_merge(PyramidMerge::Add),
                ],
            )],
        );
        assert_eq!(config.try_out_channels().unwrap(), vec![5, 6]);
        let fusion: PyramidFusion = config.init(&device);
        let level = |seed, c, [h, w]: [usize; 2]| {
            seeded_tensor::<4>(seed, [2, c, h, w], Distribution::Default, &device)
        };
        let [a, b] = [level(1, 4, [7, 9]), level(2, 6, [4, 5])];

        let step = &fusion.passes[0].steps[0];
        let carry = step.carry.as_ref().expect("a carry");
        let l0 = step
            .fuse
            .forward(carry.forward(interpolated(b.clone(), [7, 9], true)) + a.clone());
        let out = fusion.forward(vec![a, b.clone()]);
        for (actual, expected) in out.into_iter().zip([l0, b]) {
            assert_tensors_close(&actual, &expected, ROUNDING);
        }
    }

    /// Carry steps that do not take the resampled level's channels, or that
    /// do not keep its resolution, are `Constraint`; so is an add they do
    /// not match.
    #[test]
    fn test_illegal_carry() {
        let fusion = |carry| {
            PyramidFusionConfig::new(
                vec![4, 6],
                vec![PyramidPassConfig::new(
                    PyramidDirection::TopDown,
                    vec![
                        PyramidStepConfig::new(
                            resize(PyramidResizeTarget::Neighbour, true),
                            conv([4, 4], 1, 1),
                        )
                        .with_carry(Some(carry))
                        .with_merge(PyramidMerge::Add),
                    ],
                )],
            )
        };
        fusion(conv([6, 4], 3, 1)).try_validate().unwrap();
        ErrorMatcher::constraint()
            .constraint_on("PyramidPassConfig", "steps[0].carry")
            .assert_err(&fusion(conv([5, 4], 1, 1)).try_validate());
        ErrorMatcher::constraint()
            .constraint_on("PyramidPassConfig", "steps[0].carry")
            .message_contains("keeps its input's resolution")
            .assert_err(&fusion(conv([6, 4], 3, 2)).try_validate());
        ErrorMatcher::constraint()
            .constraint_on("PyramidPassConfig", "steps[0].merge")
            .assert_err(&fusion(conv([6, 3], 1, 1)).try_validate());
    }

    /// Fused levels, finest first, each interpolated as DPT interpolates its
    /// fusion layer's result (bilinear, corner-aligned): to the next finer
    /// level's size, the finest by 2.
    fn dpt_interpolated(levels: Vec<Tensor<4>>) -> Vec<Tensor<4>> {
        let sizes: Vec<[usize; 2]> = levels
            .iter()
            .map(|x| {
                let [_, _, h, w] = x.dims();
                [h, w]
            })
            .collect();
        levels
            .into_iter()
            .enumerate()
            .map(|(i, x)| {
                let size = match i {
                    0 => sizes[0].map(|side| 2 * side),
                    _ => sizes[i - 1],
                };
                interpolated(x, size, true)
            })
            .collect()
    }

    /// The largest absolute difference between `a` and `b`.
    fn max_abs_diff(
        a: Tensor<4>,
        b: Tensor<4>,
    ) -> f64 {
        (a - b).abs().max().into_scalar()
    }

    /// DPT's fusion ([`toy_dpt_fusion`], levels of 4, 5, 6 and 7 channels at
    /// 12x16, 6x8, 3x4 and 2x2, to 6 channels) is transformers' fusion stage
    /// but for its order: the out-conv before the interpolation, which it
    /// commutes with. Each level, interpolated as transformers interpolates
    /// it, is that layer's result up to rounding, on unit-normal levels: a
    /// max abs diff of `3.6e-7` in f32 (measured on wgpu), held to
    /// [`REORDER`]; `6.7e-16` in f64 on the CPU, held to `1e-12`.
    #[test]
    #[serial]
    fn test_dpt_fusion_is_transformers_up_to_order() {
        let config = toy_dpt_fusion(vec![4, 5, 6, 7], 6);
        assert_eq!(config.try_out_channels().unwrap(), vec![6; 4]);
        let (device, _memory) = guarded_performance_device();
        let fusion: PyramidFusion = config.init(&device);
        let levels: Vec<Tensor<4>> = [(4, [12, 16]), (5, [6, 8]), (6, [3, 4]), (7, [2, 2])]
            .into_iter()
            .enumerate()
            .map(|(i, (c, [h, w]))| {
                let normal = Distribution::Normal(0.0, 1.0);
                seeded_tensor::<4>(i as u64 + 1, [2, c, h, w], normal, &device)
            })
            .collect();

        let actual = dpt_interpolated(fusion.forward(levels.clone()));
        let expected = dpt_fusion_reference(&fusion, levels.clone());
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert_tensors_close(&actual, &expected, REORDER);
        }

        let cpu = cpu_device();
        if !cpu.supports_dtype(DType::F64) {
            return;
        }
        let fusion = fusion.fork(&cpu).map(&mut DTypeMapper::new(DType::F64));
        let levels: Vec<Tensor<4>> = levels
            .into_iter()
            .map(|x| x.to_device(&cpu).cast(DType::F64))
            .collect();
        let actual = dpt_interpolated(fusion.forward(levels.clone()));
        let expected = dpt_fusion_reference(&fusion, levels);
        let worst = actual
            .into_iter()
            .zip(expected)
            .map(|(a, e)| {
                assert_eq!(a.dtype(), DType::F64);
                max_abs_diff(a, e)
            })
            .fold(0.0f64, f64::max);
        assert!(worst < 1e-12, "{worst:e}");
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
            guarded_performance_device,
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
            PyramidStepConfig::new(PyramidResampleConfig::nearest(2), aggregation(r#in, out))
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
        let (device, _memory) = guarded_performance_device();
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
