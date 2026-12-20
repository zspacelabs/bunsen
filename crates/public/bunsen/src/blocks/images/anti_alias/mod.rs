//! # Anti-aliased downsampling
//!
//! A strided conv aliases: it samples before it low-passes. An anti-aliased
//! net moves the stride off the conv onto a pool that smooths first.
//!
//! - [`BlurPool2d`]: a fixed binomial blur, then the stride: the input
//!   reflect-padded, each channel convolved with the outer product of `C(n-1,
//!   k) / 2^(n-1)`.
//!
//! The other anti-aliasing pool, an average pool of the stride, is burn's.
//! Both are [`MapStep2d`](crate::blocks::maps::MapStep2d) kinds, placed in a
//! unit's path where the unit strides. Neither has parameters: a blur's
//! filter is computed in its forward, in the input's dtype, and is never
//! saved.
//!
//! ## Discussion
//!
//! The method is "Making Convolutional Networks Shift-Invariant Again"
//! ([Zhang 2019][ref:zhang2019aa]). [`BlurPool2d`] is
//! timm's `BlurPool2d`; the average pool is timm's `nn.AvgPool2d` as
//! `aa_layer`. timm keeps the blur's filter as a non-persistent buffer, so no
//! checkpoint carries it.
//!
//! [ref:zhang2019aa]: https://arxiv.org/abs/1904.11486

mod blur_pool;

pub use blur_pool::*;
