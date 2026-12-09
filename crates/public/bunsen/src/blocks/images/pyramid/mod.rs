//! # Feature pyramids
//!
//! A *feature pyramid* is a list of maps of decreasing resolution, finest
//! first: a backbone's outputs at several strides, its *levels*. The types
//! here mix and read them.
//!
//! - [`PyramidFusion`]: passes over the levels. A [`PyramidPass`] walks them
//!   top-down (coarsest to finest) or bottom-up; the level it starts from
//!   passes through, and each later one becomes `fuse(cat(resample(carried),
//!   level))`, `carried` the neighbouring level's result. A resample is a
//!   nearest upsample, a transposed conv (a learned upsample) or a sequence of
//!   steps (a strided conv block); a fuse is a sequence of steps (an
//!   aggregation). It returns as many levels as it reads, at their resolutions.
//!
//! ## Discussion
//!
//! - A feature pyramid network's top-down path, and a path-aggregation
//!   network's top-down then bottom-up paths (FPN,
//!   [arXiv:1612.03144](https://arxiv.org/abs/1612.03144); `PANet`,
//!   [arXiv:1803.01534](https://arxiv.org/abs/1803.01534)), are pass lists.
//!   A merge that adds rather than concatenates, and a lateral conv on each
//!   level before a pass, are not modelled yet.

mod pyramid_fusion;

pub use pyramid_fusion::*;
