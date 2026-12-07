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
//!   - a drop block ([`DropBlock2d`]), the identity outside training.
//!
//!   [`MapStep2dMeta`] gives a step's channels (a pool, pad, blur, activation
//!   or drop block takes any and passes them through) and its geometry
//!   (stride, output resolution).
//! - [`MapSeq2d`]: steps in order. Building one
//!   [validates](MapSeq2dMeta::try_validate) that it is non-empty and that each
//!   step that requires input channels gets the channels the steps before it
//!   produce. [`forward_taps`](MapSeq2d::forward_taps) returns every step's
//!   output.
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
//!   [`forward_taps`](MapSeq2d::forward_taps).
//! - A conv net's stem pools are short step runs: timm's `MaxPool2dSame` is a
//!   SAME max pool, `BiT`'s zero-padded pool a zero pad then a max pool, and
//!   the anti-aliased stem pool a stride-1 max pool then a blur.
//!
//! [`ConvBlock2d`]: crate::blocks::conv::ConvBlock2d
//! [`PreActConv`]: crate::blocks::conv::PreActConv
//! [`NormAct`]: crate::blocks::conv::NormAct
//! [`BlurPool2d`]: crate::blocks::images::anti_alias::BlurPool2d
//! [`DropBlock2d`]: crate::blocks::images::drop::drop_block::DropBlock2d

mod constant_pad_2d;
mod map_seq_1d;
mod map_seq_2d;
mod map_step_1d;
mod map_step_2d;

pub use constant_pad_2d::*;
pub use map_seq_1d::*;
pub use map_seq_2d::*;
pub use map_step_1d::*;
pub use map_step_2d::*;
