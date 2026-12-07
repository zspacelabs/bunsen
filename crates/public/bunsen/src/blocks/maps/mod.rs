//! # Feature-map sequences
//!
//! A *feature map* is a channels-first tensor: `[batch, channels, length]` in
//! 1D, `[batch, channels, height, width]` in 2D. The types here run *steps*
//! over one in order. A step is a conv / norm / activation block, or in 2D a
//! max pool.
//!
//! - [`MapStep2d`]: one step. [`MapStep2dMeta`] gives its channels (a pool
//!   takes any and passes them through) and its geometry (stride, output
//!   resolution).
//! - [`MapSeq2d`]: steps in order. Building one
//!   [validates](MapSeq2dMeta::try_validate) that it is non-empty and that each
//!   step that requires input channels gets the channels the steps before it
//!   produce. [`forward_taps`](MapSeq2d::forward_taps) returns every step's
//!   output.
//!
//! In 1D, [`MapStep1d`] and [`MapSeq1d`] are the same, over a length.
//!
//! A sequence of conv blocks is [`MapSeq2dConfig::convs`] or
//! [`MapSeq1dConfig::convs`].
//!
//! ## Discussion
//!
//! - A pooling pyramid's chained pools are max pool steps; their taps are
//!   [`forward_taps`](MapSeq2d::forward_taps).

mod map_seq_1d;
mod map_seq_2d;
mod map_step_1d;
mod map_step_2d;

pub use map_seq_1d::*;
pub use map_seq_2d::*;
pub use map_step_1d::*;
pub use map_step_2d::*;
