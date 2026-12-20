//! # Feature-map sequences
//!
//! A *feature map* is a channels-first tensor: `[batch, channels, length]` in
//! 1D, `[batch, channels, height, width]` in 2D. The types here run *steps*
//! over one in order.
//!
//! - [`MapStep2d`]: one step. Its kinds:
//!   - a conv block, its norm after the conv ([`ConvBlock2d`]) or before it
//!     ([`PreActConv`]);
//!   - a norm and an activation ([`NormAct`]), or an activation alone;
//!   - a max or average pool, with explicit, asymmetric or SAME padding and
//!     ceil mode;
//!   - a constant pad ([`ConstantPad2d`]);
//!   - a binomial blur that strides ([`BlurPool2d`]);
//!   - a channel attention ([`ChannelAttention`]);
//!   - self-attention over the map's positions ([`SpatialSelfAttention`]), or
//!     over a clip's frames at each position ([`FrameSelfAttention`]): a batch
//!     of clips;
//!   - a spatial mixer ([`Res2Conv`], [`SplitAttn`], [`SelectiveKernel`]);
//!   - a residual around an inner sequence ([`MapResidual2d`]);
//!   - an aggregation over a chain of steps ([`MapAggregate2d`]);
//!   - a drop around wrapped steps ([`MapDrop2d`]);
//!   - a per-channel affine, exponentiated, after an optional clamp
//!     ([`MapExpAffine2d`]): a log-space regression's output;
//!   - a fixed scale ([`MapScale2d`]): a bounded regression's range.
//!
//!   [`MapStep2dMeta`] gives a step's channels (a pool, pad, blur or
//!   activation takes any and passes them through) and its geometry (stride,
//!   output resolution).
//!   [`map_forward`](MapStep2d::map_forward) runs a function at the step's
//!   regularizer site: between a conv block's norm and its activation, else
//!   on its output.
//!   [`forward_with_frame_attention`](MapStep2d::forward_with_frame_attention)
//!   runs each frame attention in it, nested ones too, by a caller's
//!   [`FrameAttentionRun`] (a streaming forward's), in forward order.
//! - [`MapDrop2d`]: a drop block ([`DropBlock2d`]) at its wrapped steps'
//!   regularizer site, the identity outside training or at a drop probability
//!   of 0. Its channels and geometry are its steps'.
//! - [`MapResidual2d`]: `act(shortcut(p) + drop_path(γ ⊙ path(p)))`, where `p`
//!   is the input after an optional pre-activation, `path` an inner
//!   [`MapSeq2d`], `γ` an optional per-channel layer scale, and the shortcut
//!   the input, the raw input, a projection (a second sequence, to the path's
//!   channels at its stride), or none.
//! - [`MapAggregate2d`]: an entry splits the input into a bypass and a chain's
//!   input (a conv's channel halves, two projections, or the whole of one conv
//!   with no bypass); the chain's steps run; the bypass and the chain maps it
//!   keeps (all of them, from the chain's input on, or the last) are
//!   concatenated, bypass first or last; and a conv block fuses them.
//! - [`MapSeq2d`]: steps in order. Building one
//!   [validates](MapSeq2dMeta::try_validate) that it is non-empty and that each
//!   step that requires input channels gets the channels the steps before it
//!   produce. [`forward_taps`](MapSeq2d::forward_taps) returns every step's
//!   output, and [`with_drop_block`](MapSeq2d::with_drop_block) sets every
//!   drop's options.
//!
//! In 1D, [`MapStep1d`] and [`MapSeq1d`] are the same, over a length; their
//! one step kind is a conv block.
//!
//! A sequence of conv blocks is [`MapSeq2dConfig::convs`] or
//! [`MapSeq1dConfig::convs`].
//!
//! ## Discussion
//!
//! - A pooling pyramid's chained pools are max pool steps; their taps are
//!   [`forward_taps`](MapSeq2d::forward_taps). A serial pooling pyramid is an
//!   aggregation of them: a whole entry, keep all.
//! - A cross-stage block is an aggregation: halves and a chain of residual
//!   steps, keep all; or two projections, keep last, the chain first.
//! - A residual unit is a residual step: `ResNet`'s basic and bottleneck units
//!   are a path of conv steps (the mixer in a drop), an identity or projection
//!   shortcut, and an activation after the add; anti-aliasing and channel
//!   attention are steps where the unit places them. A pre-activation unit has
//!   a `pre`.
//! - A `ConvNeXt` block is a residual of a depthwise conv with a channel layer
//!   norm and two `1x1` convs, with a layer scale.
//! - A conv net's stem pools are short step runs: timm's `MaxPool2dSame` is a
//!   SAME max pool, `BiT`'s zero-padded pool a zero pad then a max pool, and
//!   the anti-aliased stem pool a stride-1 max pool then a blur.
//!
//! ## Architecture
#![doc = architecture_doc!("map_algebra/summary")]
//!
#![doc = architecture_doc!("map_algebra/steps")]
//!
#![doc = architecture_doc!("map_algebra/sequences")]
//!
#![doc = architecture_doc!("map_algebra/residual")]
//!
#![doc = architecture_doc!("map_algebra/aggregation")]
//!
#![doc = architecture_doc!("map_algebra/drop")]
//!
#![doc = architecture_doc!("map_algebra/tails")]
//!
//! [`ConvBlock2d`]: crate::blocks::conv::ConvBlock2d
//! [`PreActConv`]: crate::blocks::conv::PreActConv
//! [`NormAct`]: crate::blocks::conv::NormAct
//! [`BlurPool2d`]: crate::blocks::images::anti_alias::BlurPool2d
//! [`DropBlock2d`]: crate::blocks::images::drop::drop_block::DropBlock2d
//! [`ChannelAttention`]: crate::blocks::images::attention::ChannelAttention
//! [`SpatialSelfAttention`]: crate::blocks::images::attention::SpatialSelfAttention
//! [`FrameSelfAttention`]: crate::blocks::images::attention::FrameSelfAttention
//! [`Res2Conv`]: crate::blocks::images::mixers::Res2Conv
//! [`SplitAttn`]: crate::blocks::images::mixers::SplitAttn
//! [`SelectiveKernel`]: crate::blocks::images::mixers::SelectiveKernel
//!
//! [mp:depth_outputs]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html
//! [mp:frame_attention]: https://zspacelabs.ai/bunsen/book/modelopedia/d-frames.html
//! [mp:residual_unit]: https://zspacelabs.ai/bunsen/book/modelopedia/c-residual.html
//! [mp:shortcut]: https://zspacelabs.ai/bunsen/book/modelopedia/c-shortcut.html
//! [mp:structured_dropout]: https://zspacelabs.ai/bunsen/book/modelopedia/c-drop.html
//! [ref:ghiasi2018]: https://arxiv.org/abs/1810.12890
//! [ref:he2016]: https://arxiv.org/abs/1512.03385
//! [ref:liu2022convnext]: https://arxiv.org/abs/2201.03545
//! [ref:touvron2021cait]: https://arxiv.org/abs/2103.17239
//! [ref:wang2020cspnet]: https://arxiv.org/abs/1911.11929
#![doc = embed_doc_image::embed_image!("fig:map_aggregate", "doc/architecture/fig/map_aggregate.svg")]

mod constant_pad_2d;
mod map_aggregate_2d;
mod map_drop_2d;
mod map_exp_affine_2d;
mod map_residual_2d;
mod map_scale_2d;
mod map_seq_1d;
mod map_seq_2d;
mod map_step_1d;
mod map_step_2d;
mod map_step_2d_kinds;
mod seq_chain;

pub use constant_pad_2d::*;
pub use map_aggregate_2d::*;
pub use map_drop_2d::*;
pub use map_exp_affine_2d::*;
pub use map_residual_2d::*;
pub use map_scale_2d::*;
pub use map_seq_1d::*;
pub use map_seq_2d::*;
pub use map_step_1d::*;
pub use map_step_2d::*;
