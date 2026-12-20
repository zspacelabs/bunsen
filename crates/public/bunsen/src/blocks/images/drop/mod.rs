//! # Structured drop layers
//!
//! Regularization layers that drop *structured* pieces of an activation,
//! rather than independent elements as burn's [`Dropout`] does. Each is a
//! parameter-free `Module` that holds its settings and applies the matching
//! [`crate::ops::drop`] function only when autodiff is enabled (training);
//! otherwise it passes its input through.
//!
//! - [`DropBlock2d`](drop_block::DropBlock2d), built by
//!   [`DropBlock2dConfig`](drop_block::DropBlock2dConfig), wraps
//!   [`drop_block_2d`](crate::ops::drop::drop_block_2d). The config's one field
//!   is a [`DropBlockOptions`](crate::ops::drop::DropBlockOptions) value
//!   (re-exported in [`drop_block`]), whose block size is a
//!   [`SizeSpec`](crate::ops::drop::SizeSpec) per axis.
//!
//!   `DropBlock` drops contiguous blocks of activations instead of
//!   independent pixels.
//!   For convnets this is a much stronger regularizer than plain dropout:
//!   adjacent pixels are highly correlated, so dropping independent ones
//!   barely removes information.
//! - [`DropPath`](drop_path::DropPath), built by
//!   [`DropPathConfig`](drop_path::DropPathConfig), wraps
//!   [`ops::drop::drop_path`](crate::ops::drop::drop_path);
//!   [`with_skip`](drop_path::DropPath::with_skip) runs a residual branch under
//!   it.
//!
//!   Stochastic depth zeroes the entire residual branch for a sample, with
//!   some probability, so
//!   the network sees a shorter effective depth on each training step.
//! - [`rate_table`] configures a stack of `DropPath` layers:
//!   [`linear_drop_path_rate_schedule`](rate_table::linear_drop_path_rate_schedule)
//!   ramps the drop rate linearly from 0 over the depth, and
//!   [`DropPathRateDepthTable`](rate_table::DropPathRateDepthTable) splits that
//!   ramp across stages of given depths.
//!
//! ## Discussion
//!
//! `DropBlock` is [Ghiasi et al., 2018][ref:ghiasi2018];
//! stochastic depth is [Huang et al., 2016][ref:huang2016].
//! The linear ramp is timm's.
//!
//! Swin Transformer V2 ramps its drop-path rate linearly from 0 over the depth,
//! as [`linear_drop_path_rate_schedule`](rate_table::linear_drop_path_rate_schedule)
//! does.
//!
//! [`Dropout`]: burn::nn::Dropout
//!
//! [ref:ghiasi2018]: https://arxiv.org/abs/1810.12890
//! [ref:huang2016]: https://arxiv.org/abs/1603.09382

pub mod drop_block;
pub mod drop_path;
pub mod rate_table;
