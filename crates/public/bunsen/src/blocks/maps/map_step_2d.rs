//! `MapStep2d`: one step of a `MapSeq2d`.

use alloc::{
    format,
    vec,
    vec::Vec,
};

use burn::{
    config::Config,
    module::Module,
    nn::{
        PaddingConfig2d,
        pool::{
            AvgPool2d,
            AvgPool2dConfig,
            MaxPool2d,
            MaxPool2dConfig,
        },
    },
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
            ConvBlock2d,
            ConvBlock2dConfig,
            NormAct,
            NormActConfig,
            PreActConv,
            PreActConvConfig,
        },
        images::{
            anti_alias::{
                BlurPool2d,
                BlurPool2dConfig,
            },
            attention::{
                ChannelAttention,
                ChannelAttentionConfig,
                FrameSelfAttention,
                FrameSelfAttentionConfig,
                SpatialSelfAttention,
                SpatialSelfAttentionConfig,
            },
            mixers::{
                Res2Conv,
                Res2ConvConfig,
                SelectiveKernel,
                SelectiveKernelConfig,
                SplitAttn,
                SplitAttnConfig,
            },
        },
        maps::{
            ConstantPad2d,
            ConstantPad2dConfig,
            MapAggregate2d,
            MapAggregate2dConfig,
            MapDrop2d,
            MapDrop2dConfig,
            MapExpAffine2d,
            MapExpAffine2dConfig,
            MapResidual2d,
            MapResidual2dConfig,
            MapScale2d,
            MapScale2dConfig,
            MapSeq2dMeta,
        },
    },
    burner::module::ModuleInit,
    errors::{
        BunsenResult,
        ConstraintError,
    },
    ops::drop::DropBlockOptions,
};

/// [`MapStep2d`] Meta: a step's channels and geometry.
///
/// Implemented by [`MapStep2dConfig`] and [`MapStep2d`], which forward to
/// their variant's ([`MapStep2dConfig::as_step_meta`],
/// [`MapStep2d::as_step_meta`]), and by the config and the module of each
/// step kind; [`MapSeq2dMeta`](super::MapSeq2dMeta) folds it through a
/// sequence.
pub trait MapStep2dMeta {
    /// The input channels the step requires; `None` when it takes any (a
    /// pool, a pad, an activation).
    fn in_channels(&self) -> Option<usize>;

    /// The output channels for an input of `in_channels` channels.
    fn out_channels_for(
        &self,
        in_channels: usize,
    ) -> usize;

    /// The stride; `[height, width]`.
    fn stride(&self) -> [usize; 2];

    /// Predicts the output resolution for an input resolution.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) if the input has
    /// no legal output (a window that does not fit the padded input).
    fn try_output_resolution(
        &self,
        input_resolution: [usize; 2],
    ) -> BunsenResult<[usize; 2]>;

    /// The window of each frame attention in the step, its nested steps'
    /// included, in forward order: the
    /// [`frames`](crate::blocks::images::attention::FrameSelfAttentionMeta::frames)
    /// of one clip each takes. None for a step that mixes no frames, by
    /// default.
    fn frame_windows(&self) -> Vec<usize> {
        Vec::new()
    }
}

/// [`MapStep2d`] Config.
///
/// ## Discussion
///
/// The pools are burn's, and their SAME padding is timm's
/// (`MaxPool2dSame`, `AvgPool2dSame`) wherever the two agree: an undilated
/// max pool, and an average that counts its padding. The two other corners,
/// a dilated SAME max pool (timm counts the dilation in the padding, burn
/// does not) and a SAME average that leaves its padding out of the count
/// (timm pads by hand, so its zeros always count), are refused at
/// [`try_init`](ModuleInit::try_init). The pools' ceil-mode rule, a last
/// partial window counted unless it starts in the end padding, is torch's.
#[derive(Config, Debug)]
// A few per sequence: the variants' size gap costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
pub enum MapStep2dConfig {
    /// A conv, then a norm and an activation.
    Conv(ConvBlock2dConfig),

    /// A norm and an activation, then a conv.
    PreActConv(PreActConvConfig),

    /// A norm and an activation; its channels are the norm's features
    /// (any, for the identity).
    NormAct(NormActConfig),

    /// An activation.
    Act(BunsenActivationConfig),

    /// A max pool. SAME padding pads `-inf`, for `ceil(size / stride)`
    /// outputs; a SAME pool is undilated.
    MaxPool(MaxPool2dConfig),

    /// An average pool. SAME padding pads zeros, which count
    /// (`count_include_pad`).
    AvgPool(AvgPool2dConfig),

    /// A constant pad.
    Pad(ConstantPad2dConfig),

    /// A binomial blur, then a stride.
    Blur(BlurPool2dConfig),

    /// A drop block at the wrapped steps' regularizer site
    /// ([`MapDrop2d`]).
    Drop(MapDrop2dConfig),

    /// A channel attention: the map's channels gated by the map.
    ChannelAttention(ChannelAttentionConfig),

    /// Self-attention over the map's positions.
    SpatialAttention(SpatialSelfAttentionConfig),

    /// Self-attention over a clip's frames at each position: the batch is
    /// clips of the config's `frames`.
    FrameAttention(FrameSelfAttentionConfig),

    /// A scale split (a spatial mixer).
    Res2(Res2ConvConfig),

    /// Split attention (a spatial mixer).
    SplitAttn(SplitAttnConfig),

    /// A selective kernel (a spatial mixer).
    SelectiveKernel(SelectiveKernelConfig),

    /// A residual around an inner sequence.
    Residual(MapResidual2dConfig),

    /// An aggregation over a chain of steps ([`MapAggregate2d`]).
    Aggregate(MapAggregate2dConfig),

    /// A per-channel affine, exponentiated, after an optional clamp
    /// ([`MapExpAffine2d`]).
    ExpAffine(MapExpAffine2dConfig),

    /// A fixed scale ([`MapScale2d`]).
    Scale(MapScale2dConfig),
}

impl MapStep2dMeta for MapStep2dConfig {
    fn in_channels(&self) -> Option<usize> {
        self.as_step_meta().in_channels()
    }

    fn frame_windows(&self) -> Vec<usize> {
        match self {
            Self::FrameAttention(a) => vec![a.frames],
            Self::Residual(r) => r.path.frame_windows(),
            Self::Aggregate(a) => a.chain.frame_windows(),
            Self::Drop(d) => d.inner.frame_windows(),
            _ => Vec::new(),
        }
    }

    fn out_channels_for(
        &self,
        in_channels: usize,
    ) -> usize {
        self.as_step_meta().out_channels_for(in_channels)
    }

    fn stride(&self) -> [usize; 2] {
        self.as_step_meta().stride()
    }

    fn try_output_resolution(
        &self,
        input_resolution: [usize; 2],
    ) -> BunsenResult<[usize; 2]> {
        self.as_step_meta().try_output_resolution(input_resolution)
    }
}

impl MapStep2dConfig {
    /// The step's kind's own [`MapStep2dMeta`]: the config the variant
    /// holds.
    pub fn as_step_meta(&self) -> &dyn MapStep2dMeta {
        match self {
            Self::Conv(c) => c,
            Self::PreActConv(c) => c,
            Self::NormAct(c) => c,
            Self::Act(c) => c,
            Self::MaxPool(c) => c,
            Self::AvgPool(c) => c,
            Self::Pad(c) => c,
            Self::Blur(c) => c,
            Self::Drop(c) => c,
            Self::ChannelAttention(c) => c,
            Self::SpatialAttention(c) => c,
            Self::FrameAttention(c) => c,
            Self::Res2(c) => c,
            Self::SplitAttn(c) => c,
            Self::SelectiveKernel(c) => c,
            Self::Residual(c) => c,
            Self::Aggregate(c) => c,
            Self::ExpAffine(c) => c,
            Self::Scale(c) => c,
        }
    }

    /// The step a drop wraps (the last of its steps, through nested
    /// sequences of one drop each), or this step when it is not a drop.
    pub fn dropped_step(&self) -> &Self {
        match self {
            Self::Drop(drop) => drop
                .inner
                .steps
                .last()
                .map_or(self, MapStep2dConfig::dropped_step),
            step => step,
        }
    }
}

/// Builds the variant's step.
///
/// # Errors
///
/// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
/// [`ConstraintError`] cause, for a norm-and-activation step whose norm
/// states no features (other than the identity), a dilated SAME max pool,
/// or a SAME average pool that leaves its padding out of the count; as the
/// variant's own `try_init`.
impl ModuleInit<MapStep2d> for MapStep2dConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<MapStep2d> {
        Ok(match self {
            Self::Conv(c) => MapStep2d::Conv(c.try_init(device)?),
            Self::PreActConv(c) => MapStep2d::PreActConv(c.try_init(device)?),
            Self::NormAct(c) => {
                // The identity has no features; any other norm states its own.
                let features = c.norm.num_features();
                if features == 0 && c.norm.axis().is_some() {
                    return Err(ConstraintError::zero_or_empty(
                        "MapStep2dConfig",
                        "NormAct.norm.num_features",
                    )
                    .into());
                }
                MapStep2d::NormAct(c.try_init(features, device)?)
            }
            Self::Act(c) => MapStep2d::Act(c.try_init(device)?),
            Self::MaxPool(c) => {
                if c.padding == PaddingConfig2d::Same && c.dilation != [1, 1] {
                    return Err(ConstraintError::custom(
                        "MapStep2dConfig",
                        "MaxPool.dilation",
                        format!(
                            "a SAME max pool of dilation {:?}: SAME pads for the undilated \
                             kernel, so a SAME pool is undilated",
                            c.dilation
                        ),
                    )
                    .into());
                }
                MapStep2d::MaxPool(c.init())
            }
            Self::AvgPool(c) => {
                if c.padding == PaddingConfig2d::Same && !c.count_include_pad {
                    return Err(ConstraintError::custom(
                        "MapStep2dConfig",
                        "AvgPool.count_include_pad",
                        "a SAME average pool counts its zero padding",
                    )
                    .into());
                }
                MapStep2d::AvgPool(c.init())
            }
            Self::Pad(c) => MapStep2d::Pad(c.init()),
            Self::Blur(c) => MapStep2d::Blur(c.try_init(device)?),
            Self::Drop(c) => MapStep2d::Drop(c.try_init(device)?),
            Self::ChannelAttention(c) => MapStep2d::ChannelAttention(c.try_init(device)?),
            Self::SpatialAttention(c) => MapStep2d::SpatialAttention(c.try_init(device)?),
            Self::FrameAttention(c) => MapStep2d::FrameAttention(c.try_init(device)?),
            Self::Res2(c) => MapStep2d::Res2(c.try_init(device)?),
            Self::SplitAttn(c) => MapStep2d::SplitAttn(c.try_init(device)?),
            Self::SelectiveKernel(c) => MapStep2d::SelectiveKernel(c.try_init(device)?),
            Self::Residual(c) => MapStep2d::Residual(c.try_init(device)?),
            Self::Aggregate(c) => MapStep2d::Aggregate(c.try_init(device)?),
            Self::ExpAffine(c) => MapStep2d::ExpAffine(c.try_init(device)?),
            Self::Scale(c) => MapStep2d::Scale(c.try_init(device)?),
        })
    }
}

/// One step of a [`MapSeq2d`](super::MapSeq2d): a conv block (norm after, or
/// before), a norm and activation, an activation, a pool, a pad, a blur, a
/// channel attention, a self-attention over the map's positions or over a
/// clip's frames, a spatial mixer, a residual around an inner sequence,
/// an aggregation over a chain of steps, a drop block at wrapped steps'
/// regularizer site, a per-channel affine, exponentiated, or a fixed scale.
///
/// Built by [`MapStep2dConfig`].
/// Implements [`MapStep2dMeta`].
#[derive(Module, Debug)]
// A few per sequence: the variants' size gap costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
pub enum MapStep2d {
    /// A conv, then a norm and an activation.
    Conv(ConvBlock2d),

    /// A norm and an activation, then a conv.
    PreActConv(PreActConv),

    /// A norm and an activation.
    NormAct(NormAct),

    /// An activation.
    Act(BunsenActivation),

    /// A max pool.
    MaxPool(MaxPool2d),

    /// An average pool.
    AvgPool(AvgPool2d),

    /// A constant pad.
    Pad(ConstantPad2d),

    /// A binomial blur, then a stride.
    Blur(BlurPool2d),

    /// A drop block at the wrapped steps' regularizer site.
    Drop(MapDrop2d),

    /// A channel attention.
    ChannelAttention(ChannelAttention),

    /// Self-attention over the map's positions.
    SpatialAttention(SpatialSelfAttention),

    /// Self-attention over a clip's frames at each position.
    FrameAttention(FrameSelfAttention),

    /// A scale split.
    Res2(Res2Conv),

    /// Split attention.
    SplitAttn(SplitAttn),

    /// A selective kernel.
    SelectiveKernel(SelectiveKernel),

    /// A residual around an inner sequence.
    Residual(MapResidual2d),

    /// An aggregation over a chain of steps.
    Aggregate(MapAggregate2d),

    /// A per-channel affine, exponentiated.
    ExpAffine(MapExpAffine2d),

    /// A fixed scale.
    Scale(MapScale2d),
}

impl MapStep2dMeta for MapStep2d {
    fn in_channels(&self) -> Option<usize> {
        self.as_step_meta().in_channels()
    }

    fn frame_windows(&self) -> Vec<usize> {
        match self {
            Self::FrameAttention(a) => vec![a.frames],
            Self::Residual(r) => r.path.frame_windows(),
            Self::Aggregate(a) => a.chain.frame_windows(),
            Self::Drop(d) => d.inner.frame_windows(),
            _ => Vec::new(),
        }
    }

    fn out_channels_for(
        &self,
        in_channels: usize,
    ) -> usize {
        self.as_step_meta().out_channels_for(in_channels)
    }

    fn stride(&self) -> [usize; 2] {
        self.as_step_meta().stride()
    }

    fn try_output_resolution(
        &self,
        input_resolution: [usize; 2],
    ) -> BunsenResult<[usize; 2]> {
        self.as_step_meta().try_output_resolution(input_resolution)
    }
}

/// How a forward runs each frame attention it meets: called with each
/// [`FrameSelfAttention`] and its input, in forward order, it returns that
/// step's output.
///
/// The forwards that take one ([`MapStep2d::forward_with_frame_attention`]
/// and its kin on [`MapSeq2d`](super::MapSeq2d), the residual, aggregation
/// and drop steps, and the pyramid fusion's parts) meet the frame attentions
/// their [`frame_windows`](MapStep2dMeta::frame_windows) list, in that
/// order. Their plain forwards run [`FrameSelfAttention::forward`]; a
/// streaming forward runs each on one frame with its cached history
/// ([`FrameSelfAttention::forward_streaming`]).
///
/// ## Architecture
#[doc = architecture_doc!("frame_attention/summary")]
///
/// See [Frame Attention][mp:frame_attention] for the rest: attention across
/// frames, the block, clips and windows (and where Video Depth Anything puts
/// its four), re-fed keyframes, and the streaming frame cache.
///
/// [mp:frame_attention]: https://zspacelabs.ai/bunsen/book/modelopedia/d-frames.html
/// [ref:chen2025vda]: https://arxiv.org/abs/2501.12375
/// [ref:guo2024animatediff]: https://arxiv.org/abs/2307.04725
pub type FrameAttentionRun<'a> = dyn FnMut(&FrameSelfAttention, Tensor<4>) -> Tensor<4> + 'a;

impl MapStep2d {
    /// The step's kind's own [`MapStep2dMeta`]: the module the variant
    /// holds.
    pub fn as_step_meta(&self) -> &dyn MapStep2dMeta {
        match self {
            Self::Conv(m) => m,
            Self::PreActConv(m) => m,
            Self::NormAct(m) => m,
            Self::Act(m) => m,
            Self::MaxPool(m) => m,
            Self::AvgPool(m) => m,
            Self::Pad(m) => m,
            Self::Blur(m) => m,
            Self::Drop(m) => m,
            Self::ChannelAttention(m) => m,
            Self::SpatialAttention(m) => m,
            Self::FrameAttention(m) => m,
            Self::Res2(m) => m,
            Self::SplitAttn(m) => m,
            Self::SelectiveKernel(m) => m,
            Self::Residual(m) => m,
            Self::Aggregate(m) => m,
            Self::ExpAffine(m) => m,
            Self::Scale(m) => m,
        }
    }

    /// Applies the step.
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, channels, height, width]`.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, out_height, out_width]`, as
    /// [`MapStep2dMeta`] predicts.
    pub fn forward(
        &self,
        input: Tensor<4>,
    ) -> Tensor<4> {
        match self {
            Self::Conv(b) => b.forward(input),
            Self::PreActConv(c) => c.forward(input),
            Self::NormAct(n) => n.forward(input),
            Self::Act(a) => a.forward(input),
            Self::MaxPool(p) => p.forward(input),
            Self::AvgPool(p) => p.forward(input),
            Self::Pad(p) => p.forward(input),
            Self::Blur(b) => b.forward(input),
            Self::Drop(d) => d.forward(input),
            Self::ChannelAttention(a) => a.forward(input),
            Self::SpatialAttention(a) => a.forward(input),
            Self::FrameAttention(a) => a.forward(input),
            Self::Res2(m) => m.forward(input),
            Self::SplitAttn(m) => m.forward(input),
            Self::SelectiveKernel(m) => m.forward(input),
            Self::Residual(r) => r.forward(input),
            Self::Aggregate(a) => a.forward(input),
            Self::ExpAffine(e) => e.forward(input),
            Self::Scale(s) => s.forward(input),
        }
    }

    /// Applies the step, each frame attention in it run by `attend`: a frame
    /// attention step, and those in a residual's path, an aggregation's chain
    /// and a drop's wrapped steps, in forward order. Every other step is as
    /// [`forward`](Self::forward), which this is when `attend` is
    /// [`FrameSelfAttention::forward`].
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, channels, height, width]`.
    /// - `attend`: runs each frame attention on its input.
    ///
    /// # Returns
    ///
    /// As [`forward`](Self::forward), the frame attentions' outputs
    /// `attend`'s.
    pub fn forward_with_frame_attention(
        &self,
        input: Tensor<4>,
        attend: &mut FrameAttentionRun<'_>,
    ) -> Tensor<4> {
        match self {
            Self::FrameAttention(a) => attend(a, input),
            Self::Residual(r) => r.forward_with_frame_attention(input, attend),
            Self::Aggregate(a) => a.forward_with_frame_attention(input, attend),
            Self::Drop(d) => d.forward_with_frame_attention(input, attend),
            other => other.forward(input),
        }
    }

    /// Applies the step, with `f` run at its regularizer site: between a
    /// conv block's norm and its activation ([`ConvBlock2d::map_forward`]);
    /// split attention's conv's, the same; on a pre-activation conv's, a scale
    /// split's or a selective kernel's output (their `map_forward`s); on any
    /// other step's output.
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, channels, height, width]`.
    /// - `f`: an endofunction over the map at the site.
    ///
    /// # Returns
    ///
    /// As [`Self::forward`].
    pub fn map_forward<F>(
        &self,
        input: Tensor<4>,
        f: F,
    ) -> Tensor<4>
    where
        F: FnOnce(Tensor<4>) -> Tensor<4>,
    {
        self.map_forward_with_frame_attention(input, f, &mut FrameSelfAttention::forward)
    }

    /// [`map_forward`](Self::map_forward), each frame attention in the step
    /// run by `attend` ([`forward_with_frame_attention`](Self::forward_with_frame_attention)).
    pub fn map_forward_with_frame_attention<F>(
        &self,
        input: Tensor<4>,
        f: F,
        attend: &mut FrameAttentionRun<'_>,
    ) -> Tensor<4>
    where
        F: FnOnce(Tensor<4>) -> Tensor<4>,
    {
        match self {
            Self::Conv(b) => b.map_forward(input, f),
            Self::PreActConv(c) => c.map_forward(input, f),
            Self::Res2(m) => m.map_forward(input, f),
            Self::SplitAttn(m) => m.map_forward(input, f),
            Self::SelectiveKernel(m) => m.map_forward(input, f),
            other => f(other.forward_with_frame_attention(input, attend)),
        }
    }

    /// Sets the step's drops to `options`: a drop's, and those in a
    /// residual's path, an aggregation's chain or a drop's wrapped steps,
    /// recursively: the drops [`MapSeq2d::drops`](super::MapSeq2d::drops)
    /// lists. Other steps are unchanged.
    pub fn with_drop_block(
        self,
        options: &DropBlockOptions,
    ) -> Self {
        match self {
            Self::Drop(d) => Self::Drop(
                MapDrop2d {
                    inner: d.inner.with_drop_block(options),
                    ..d
                }
                .with_options(options),
            ),
            Self::Residual(r) => Self::Residual(MapResidual2d {
                path: r.path.with_drop_block(options),
                ..r
            }),
            Self::Aggregate(a) => Self::Aggregate(a.with_drop_block(options)),
            other => other,
        }
    }

    /// Pushes the step's drops onto `out`, in forward order: a drop, then
    /// those in its wrapped steps; those in a residual's path and an
    /// aggregation's chain.
    pub(crate) fn collect_drops<'a>(
        &'a self,
        out: &mut Vec<&'a MapDrop2d>,
    ) {
        match self {
            Self::Drop(d) => {
                out.push(d);
                d.inner.collect_drops(out);
            }
            Self::Residual(r) => r.path.collect_drops(out),
            Self::Aggregate(a) => a.chain.collect_drops(out),
            _ => {}
        }
    }

    /// Pushes the step's residuals onto `out`, in forward order: a residual,
    /// then those in its path; those in an aggregation's chain and in a
    /// drop's wrapped steps.
    pub(crate) fn collect_residuals<'a>(
        &'a self,
        out: &mut Vec<&'a MapResidual2d>,
    ) {
        match self {
            Self::Residual(r) => {
                out.push(r);
                r.path.collect_residuals(out);
            }
            Self::Aggregate(a) => a.chain.collect_residuals(out),
            Self::Drop(d) => d.inner.collect_residuals(out),
            _ => {}
        }
    }

    /// The step with `f` applied to each of its residuals, in
    /// [`MapSeq2d::residuals`](super::MapSeq2d::residuals)' order: a residual
    /// before those in its path.
    pub fn map_residuals<F>(
        self,
        f: &mut F,
    ) -> Self
    where
        F: FnMut(MapResidual2d) -> MapResidual2d,
    {
        match self {
            Self::Residual(r) => {
                let r = f(r);
                Self::Residual(MapResidual2d {
                    path: r.path.map_residuals(f),
                    ..r
                })
            }
            Self::Aggregate(a) => Self::Aggregate(MapAggregate2d {
                chain: a.chain.map_residuals(f),
                ..a
            }),
            Self::Drop(d) => Self::Drop(MapDrop2d {
                inner: d.inner.map_residuals(f),
                ..d
            }),
            other => other,
        }
    }
}

/// The steps' metas, for a sequence's fold.
pub(crate) fn step_metas<T: MapStep2dMeta>(steps: &[T]) -> Vec<&dyn MapStep2dMeta> {
    steps.iter().map(|s| s as &dyn MapStep2dMeta).collect()
}

#[cfg(test)]
mod tests {
    use burn::{
        nn::BatchNormConfig,
        tensor::Distribution,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::norm::BunsenNormalizationConfig,
        ops::drop::DropBlockOptions,
        support::testing::{
            cpu_device,
            seeded_tensor,
        },
    };

    fn step(config: MapStep2dConfig) -> MapStep2d {
        config.init(&cpu_device())
    }

    /// The paddings the pool tests sweep: none, symmetric, asymmetric, SAME.
    fn paddings(kernel: usize) -> Vec<PaddingConfig2d> {
        let half = kernel / 2;
        alloc::vec![
            PaddingConfig2d::Valid,
            PaddingConfig2d::Explicit(half, half, half, half),
            PaddingConfig2d::Explicit(0, 0, half, half),
            PaddingConfig2d::Same,
        ]
    }

    /// A pool's predicted resolution is the forward's, for max and average
    /// pools across kernels, strides, paddings (SAME too), dilations, ceil
    /// mode and input sizes; the two SAME corners refused at init are
    /// skipped.
    #[test]
    #[serial]
    fn test_pool_geometry_matches_forward() {
        let device = cpu_device();
        for kernel in [2, 3] {
            for stride in [1, 2, 3] {
                for padding in paddings(kernel) {
                    for ceil_mode in [false, true] {
                        let max = |dilation| {
                            MapStep2dConfig::MaxPool(
                                MaxPool2dConfig::new([kernel, kernel])
                                    .with_strides([stride, stride])
                                    .with_padding(padding.clone())
                                    .with_dilation([dilation, dilation])
                                    .with_ceil_mode(ceil_mode),
                            )
                        };
                        let avg = |count_include_pad| {
                            MapStep2dConfig::AvgPool(
                                AvgPool2dConfig::new([kernel, kernel])
                                    .with_strides([stride, stride])
                                    .with_padding(padding.clone())
                                    .with_count_include_pad(count_include_pad)
                                    .with_ceil_mode(ceil_mode),
                            )
                        };
                        let same = padding == PaddingConfig2d::Same;
                        for (config, refused) in [
                            (max(1), false),
                            (max(2), same),
                            (avg(true), false),
                            (avg(false), same),
                        ] {
                            if refused {
                                continue;
                            }
                            let module = step(config.clone());
                            for size in [5, 6, 7, 8] {
                                let label = format!("{config:?} on {size}");
                                let predicted = config.try_output_resolution([size, size + 1]).ok();
                                assert_eq!(
                                    predicted,
                                    module.try_output_resolution([size, size + 1]).ok(),
                                    "{label}"
                                );
                                let Some(predicted) = predicted else {
                                    continue;
                                };
                                let x = seeded_tensor::<4>(
                                    3,
                                    [1, 2, size, size + 1],
                                    Distribution::Default,
                                    &device,
                                );
                                let [_, _, h, w] = module.forward(x).dims();
                                assert_eq!([h, w], predicted, "{label}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// A window that does not fit the padded input is refused.
    #[test]
    fn test_pool_too_small() {
        let pool = MapStep2dConfig::MaxPool(MaxPool2dConfig::new([5, 5]));
        crate::errors::testing::ErrorMatcher::constraint()
            .assert_err(&pool.try_output_resolution([4, 9]));
    }

    /// A pool of a zero kernel or stride is refused, not divided by.
    #[test]
    fn test_pool_zero_kernel_or_stride() {
        let zero_kernel = MapStep2dConfig::MaxPool(MaxPool2dConfig::new([0, 3]));
        crate::errors::testing::ErrorMatcher::constraint()
            .constraint_on("try_pool1d_output_size", "kernel_size")
            .assert_err(&zero_kernel.try_output_resolution([8, 8]));
        let zero_stride =
            MapStep2dConfig::AvgPool(AvgPool2dConfig::new([2, 2]).with_strides([2, 0]));
        crate::errors::testing::ErrorMatcher::constraint()
            .constraint_on("try_pool1d_output_size", "stride")
            .assert_err(&zero_stride.try_output_resolution([8, 8]));
    }

    /// A pad predicts its resolution from its config; a blur of a side under
    /// 2 or of no stride, and a scale split or a selective kernel of no
    /// convs, have no output resolution: an error, not a panic.
    #[test]
    fn test_degenerate_geometry_is_refused() {
        let pad = MapStep2dConfig::Pad(ConstantPad2dConfig::new([1, 0, 0, 2]));
        assert_eq!(pad.try_output_resolution([1, 2]).unwrap(), [2, 4]);
        for (blur, field) in [
            (BlurPool2dConfig::new().with_filt_size(1), "filt_size"),
            (BlurPool2dConfig::new().with_stride(0), "stride"),
        ] {
            crate::errors::testing::ErrorMatcher::constraint()
                .constraint_on("BlurPool2d", field)
                .assert_err(&MapStep2dConfig::Blur(blur).try_output_resolution([8, 8]));
        }
        let res2 = MapStep2dConfig::Res2(Res2ConvConfig::new(4, alloc::vec![]));
        crate::errors::testing::ErrorMatcher::constraint()
            .constraint_on("Res2Conv", "convs")
            .assert_err(&res2.try_output_resolution([8, 8]));
        let sk = MapStep2dConfig::SelectiveKernel(SelectiveKernelConfig::new(
            alloc::vec![],
            false,
            ConvBlock2dConfig::new(burn::nn::conv::Conv2dConfig::new([4, 4], [1, 1])),
            burn::nn::conv::Conv2dConfig::new([4, 4], [1, 1]),
        ));
        crate::errors::testing::ErrorMatcher::constraint()
            .constraint_on("SelectiveKernel", "paths")
            .assert_err(&sk.try_output_resolution([8, 8]));
    }

    /// A norm-and-activation step whose norm states no features is refused
    /// at init, unless the norm is the identity, which has none.
    #[test]
    #[serial]
    fn test_norm_act_of_no_features() {
        let device = cpu_device();
        let unset = MapStep2dConfig::NormAct(NormActConfig::new(BatchNormConfig::new(0).into()));
        crate::errors::testing::ErrorMatcher::constraint()
            .constraint_on("MapStep2dConfig", "NormAct.norm.num_features")
            .assert_err(&unset.try_init(&device));
        let identity =
            MapStep2dConfig::NormAct(NormActConfig::new(BunsenNormalizationConfig::Identity));
        assert!(identity.try_init(&device).is_ok());
    }

    /// A SAME average pool counts its zero padding, as timm's does: a map of
    /// ones averages below one at the padded edge.
    #[test]
    #[serial]
    fn test_same_avg_counts_its_zeros() {
        let device = cpu_device();
        let pool = step(MapStep2dConfig::AvgPool(
            AvgPool2dConfig::new([2, 2]).with_padding(PaddingConfig2d::Same),
        ));
        let y = pool.forward(Tensor::ones([1, 1, 3, 3], &device));
        assert_eq!(y.dims(), [1, 1, 2, 2]);
        let values = y.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(values, [1.0, 0.5, 0.5, 0.25]);
    }

    /// A dilated SAME max pool, and a SAME average pool that leaves its
    /// padding out of the count, are refused at init, naming the field.
    #[test]
    fn test_same_pool_corners_are_refused() {
        let device = cpu_device();
        let dilated = MapStep2dConfig::MaxPool(
            MaxPool2dConfig::new([3, 3])
                .with_padding(PaddingConfig2d::Same)
                .with_dilation([1, 2]),
        );
        crate::errors::testing::ErrorMatcher::constraint()
            .constraint_on("MapStep2dConfig", "MaxPool.dilation")
            .assert_err(&dilated.try_init(&device));
        let uncounted = MapStep2dConfig::AvgPool(
            AvgPool2dConfig::new([3, 3])
                .with_padding(PaddingConfig2d::Same)
                .with_count_include_pad(false),
        );
        crate::errors::testing::ErrorMatcher::constraint()
            .constraint_on("MapStep2dConfig", "AvgPool.count_include_pad")
            .assert_err(&uncounted.try_init(&device));
    }

    /// The SAME pools equal a valid pool of the input padded by hand with
    /// [`pad_same`] (`-inf` for max, counted zeros for average), as timm's
    /// `MaxPool2dSame` and `AvgPool2dSame` compute them: odd and even kernels
    /// at strides 1 and 2, floor and ceil mode, odd and even sides, on the
    /// CPU and on the performance device.
    #[test]
    #[serial]
    fn test_same_pools_equal_hand_padded_pools() {
        use burn::tensor::{
            module::{
                avg_pool2d,
                max_pool2d,
            },
            ops::{
                AvgPoolOptions,
                MaxPoolOptions,
            },
        };

        use crate::{
            ops::conv::pad_same,
            support::testing::{
                IDENTICAL,
                ROUNDING,
                assert_tensors_close,
                guarded_performance_device,
            },
        };

        let (performance, _memory) = guarded_performance_device();
        for device in [cpu_device(), performance] {
            for kernel in [2, 3, 4, 5] {
                for stride in [1, 2] {
                    for ceil_mode in [false, true] {
                        let max = step(MapStep2dConfig::MaxPool(
                            MaxPool2dConfig::new([kernel, kernel])
                                .with_strides([stride, stride])
                                .with_padding(PaddingConfig2d::Same)
                                .with_ceil_mode(ceil_mode),
                        ));
                        let avg = step(MapStep2dConfig::AvgPool(
                            AvgPool2dConfig::new([kernel, kernel])
                                .with_strides([stride, stride])
                                .with_padding(PaddingConfig2d::Same)
                                .with_ceil_mode(ceil_mode),
                        ));
                        for [h, w] in [[7, 8], [8, 7], [6, 9]] {
                            let label = format!(
                                "kernel {kernel}, stride {stride}, ceil {ceil_mode}, [{h}, {w}] \
                                 on {device:?}"
                            );
                            let x =
                                seeded_tensor::<4>(5, [2, 3, h, w], Distribution::Default, &device);
                            let pad = |value| {
                                pad_same(x.clone(), [kernel; 2], [stride; 2], [1, 1], value)
                            };
                            let hand_max = max_pool2d(
                                pad(f32::NEG_INFINITY),
                                MaxPoolOptions::new([kernel; 2])
                                    .with_stride([stride; 2])
                                    .with_ceil_mode(ceil_mode),
                            );
                            let hand_avg = avg_pool2d(
                                pad(0.0),
                                AvgPoolOptions::new([kernel; 2])
                                    .with_stride([stride; 2])
                                    .with_ceil_mode(ceil_mode),
                            );
                            let burn_max = max.forward(x.clone());
                            assert_eq!(burn_max.dims(), hand_max.dims(), "max: {label}");
                            assert_tensors_close(&burn_max, &hand_max, IDENTICAL);
                            let burn_avg = avg.forward(x.clone());
                            assert_eq!(burn_avg.dims(), hand_avg.dims(), "avg: {label}");
                            assert_tensors_close(&burn_avg, &hand_avg, ROUNDING);
                        }
                    }
                }
            }
        }
    }

    /// A norm-and-activation step takes its norm's channels (any for the
    /// identity); activations, pools, pads and blurs take any and pass them
    /// through; a pre-activation conv maps its conv's.
    #[test]
    #[serial]
    fn test_channels() {
        let norm_act = MapStep2dConfig::NormAct(NormActConfig::new(BatchNormConfig::new(6).into()));
        assert_eq!(norm_act.in_channels(), Some(6));
        assert_eq!(step(norm_act).in_channels(), Some(6));
        let identity =
            MapStep2dConfig::NormAct(NormActConfig::new(BunsenNormalizationConfig::Identity));
        assert_eq!(identity.in_channels(), None);
        let preact = MapStep2dConfig::PreActConv(
            PreActConvConfig::new(burn::nn::conv::Conv2dConfig::new([4, 8], [3, 3]))
                .with_norm(Some(BatchNormConfig::new(0).into())),
        );
        assert_eq!(preact.in_channels(), Some(4));
        assert_eq!(preact.out_channels_for(4), 8);
        assert_eq!(preact.try_output_resolution([5, 5]).unwrap(), [3, 3]);
        for any in [
            MapStep2dConfig::Act(BunsenActivationConfig::Relu),
            MapStep2dConfig::Pad(ConstantPad2dConfig::uniform(1, 0.0)),
            MapStep2dConfig::Blur(BlurPool2dConfig::new()),
        ] {
            assert_eq!(any.in_channels(), None);
            assert_eq!(any.out_channels_for(5), 5);
        }
        assert_eq!(
            MapStep2dConfig::Blur(BlurPool2dConfig::new())
                .try_output_resolution([7, 8])
                .unwrap(),
            [4, 4]
        );
    }

    /// The mixers and channel attentions predict the channels and the
    /// resolution their forwards produce.
    #[test]
    #[serial]
    fn test_mixer_and_attention_geometry() {
        use crate::blocks::images::{
            attention::{
                EcaConfig,
                SqueezeExciteConfig,
            },
            mixers::{
                Res2ConvConfig,
                SelectiveKernelConfig,
                SplitAttnConfig,
            },
        };
        let device = cpu_device();
        let bn = || BunsenNormalizationConfig::from(BatchNormConfig::new(0));
        let relu = BunsenActivationConfig::Relu;
        for stride in [1, 2] {
            let res2_conv = ConvBlock2dConfig::new(
                burn::nn::conv::Conv2dConfig::new([4, 4], [3, 3])
                    .with_stride([stride, stride])
                    .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                    .with_bias(false),
            )
            .with_norm(Some(bn()))
            .match_norm_features();
            let res2 = Res2ConvConfig::new(4, alloc::vec![res2_conv; 3])
                .with_hierarchical(stride == 1)
                .with_pool((stride != 1).then(|| Res2ConvConfig::timm_pool(stride)));
            let configs = [
                (MapStep2dConfig::Res2(res2), Some(16), 16),
                (
                    MapStep2dConfig::SplitAttn(SplitAttnConfig::timm(
                        [8, 16],
                        3,
                        stride,
                        1,
                        1,
                        2,
                        0.25,
                        8,
                        bn(),
                        relu.clone(),
                    )),
                    Some(8),
                    16,
                ),
                (
                    MapStep2dConfig::SelectiveKernel(SelectiveKernelConfig::timm(
                        [8, 16],
                        [3, 5],
                        true,
                        stride,
                        1,
                        1,
                        0.125,
                        8,
                        true,
                        bn(),
                        relu.clone(),
                    )),
                    Some(8),
                    16,
                ),
                (
                    MapStep2dConfig::ChannelAttention(ChannelAttentionConfig::Se(
                        SqueezeExciteConfig::timm(8, 0.25),
                    )),
                    Some(8),
                    8,
                ),
                (
                    MapStep2dConfig::ChannelAttention(ChannelAttentionConfig::Eca(
                        EcaConfig::timm(8),
                    )),
                    None,
                    8,
                ),
            ];
            for (config, in_channels, out_channels) in configs {
                let module = step(config.clone());
                let channels = in_channels.unwrap_or(8);
                for meta in [&config as &dyn MapStep2dMeta, &module] {
                    assert_eq!(meta.in_channels(), in_channels, "{config:?}");
                    assert_eq!(meta.out_channels_for(channels), out_channels, "{config:?}");
                }
                let resolution = config.try_output_resolution([7, 8]).unwrap();
                let x = seeded_tensor::<4>(3, [2, channels, 7, 8], Distribution::Default, &device);
                assert_eq!(
                    module.forward(x).dims(),
                    [2, out_channels, resolution[0], resolution[1]],
                    "{config:?}"
                );
            }
        }
    }

    /// A conv block's drop sits between its norm and its activation: a
    /// probability-1 drop with no noise zeroes the block's map there, so the
    /// activation's output is `act(0)`; a pool's drop sits on its output.
    #[test]
    #[serial]
    fn test_drop_sites() {
        let device = cpu_device();
        let x = seeded_tensor::<4>(9, [1, 2, 8, 8], Distribution::Default, &device);
        let conv = MapStep2dConfig::Conv(
            ConvBlock2dConfig::new(burn::nn::conv::Conv2dConfig::new([2, 2], [1, 1]))
                .with_norm(None)
                .with_act(Some(BunsenActivationConfig::Sigmoid)),
        );
        let step: MapStep2d = conv.init(&device);
        let hooked = step.map_forward(x.clone(), |x| x.zeros_like());
        hooked.into_data().assert_eq(
            &Tensor::<4>::full([1, 2, 8, 8], 0.5, &device).into_data(),
            true,
        );
        let pool: MapStep2d = MapStep2dConfig::MaxPool(MaxPool2dConfig::new([2, 2])).init(&device);
        pool.map_forward(x, |x| x.zeros_like())
            .into_data()
            .assert_eq(&Tensor::<4>::zeros([1, 2, 4, 4], &device).into_data(), true);
    }

    /// A drop's channels and geometry are its steps'; at probability 0 it is
    /// its steps, even while training; a drop around a drop is refused.
    #[test]
    #[serial]
    fn test_drop() {
        let device = cpu_device().autodiff();
        let conv = || {
            MapStep2dConfig::Conv(
                ConvBlock2dConfig::new(
                    burn::nn::conv::Conv2dConfig::new([2, 4], [3, 3])
                        .with_stride([2, 2])
                        .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)),
                )
                .with_norm(None),
            )
        };
        let config = MapStep2dConfig::Drop(MapDrop2dConfig::around(conv()));
        assert_eq!(config.in_channels(), Some(2));
        assert_eq!(config.out_channels_for(2), 4);
        assert_eq!(config.stride(), [2, 2]);
        assert_eq!(config.try_output_resolution([7, 8]).unwrap(), [4, 4]);
        let MapStep2d::Drop(drop) = config.init(&device) else {
            panic!("a drop")
        };
        let x = seeded_tensor::<4>(9, [1, 2, 8, 8], Distribution::Default, &device);
        drop.forward(x.clone())
            .into_data()
            .assert_eq(&drop.inner.forward(x).into_data(), true);

        let nested =
            MapDrop2dConfig::around(MapStep2dConfig::Drop(MapDrop2dConfig::around(conv())));
        crate::errors::testing::ErrorMatcher::constraint()
            .message_contains("a drop around a drop")
            .assert_err(&nested.try_validate());
    }

    /// `with_drop_block` sets every drop: a sequence's, and those inside a
    /// residual's path.
    #[test]
    #[serial]
    fn test_with_drop_block() {
        use crate::blocks::maps::{
            MapResidual2dConfig,
            MapSeq2d,
            MapSeq2dConfig,
        };
        let act = || MapStep2dConfig::Act(BunsenActivationConfig::Relu);
        let drop = || MapStep2dConfig::Drop(MapDrop2dConfig::around(act()));
        let seq: MapSeq2d = MapSeq2dConfig::new(alloc::vec![
            drop(),
            act(),
            MapStep2dConfig::Residual(MapResidual2dConfig::new(MapSeq2dConfig::new(alloc::vec![
                drop()
            ]))),
        ])
        .init(&cpu_device());
        let MapStep2d::Drop(first) = &seq.steps[0] else {
            panic!("a drop")
        };
        assert_eq!(first.drop.options.drop_prob, 0.0, "off by default");
        let on = DropBlockOptions::default().with_drop_prob(0.25);
        let seq = seq.with_drop_block(&on);
        let MapStep2d::Drop(first) = &seq.steps[0] else {
            panic!("a drop")
        };
        assert_eq!(first.drop.options, on);
        let MapStep2d::Residual(residual) = &seq.steps[2] else {
            panic!("a residual")
        };
        let MapStep2d::Drop(inner) = &residual.path.steps[0] else {
            panic!("a drop")
        };
        assert_eq!(inner.drop.options, on);
    }
}
