//! # Feature pyramids
//!
//! A *feature pyramid* is a list of maps of decreasing resolution, finest
//! first: a backbone's outputs at several strides, its *levels*. The types
//! here mix and read them.
//!
//! - [`PyramidFusion`]: passes over the levels. A [`PyramidPass`] walks them
//!   top-down (coarsest to finest) or bottom-up; the level it starts from
//!   passes through, and each later one becomes `fuse(cat(resample(carried),
//!   level))`, `carried` the neighbouring level's result, or with a
//!   [`PyramidMerge::Add`] `fuse(resample(carried) + level)`. A resample is a
//!   nearest upsample, any interpolation by a scale factor (a corner-aligned
//!   bilinear one), a resize to a size given at run time (the neighbour
//!   level's, or the input image's), a transposed conv (a learned upsample) or
//!   a sequence of steps (a strided conv block); a fuse is a sequence of steps
//!   (an aggregation). Optional *laterals*, one sequence of steps per level,
//!   run before the passes. It returns as many levels as it reads, at their
//!   resolutions.
//!
//! ## Discussion
//!
//! - A feature pyramid network's top-down path, and a path-aggregation
//!   network's top-down then bottom-up paths (FPN, [Lin et al.
//!   2017][ref:lin2017fpn]; `PANet`, [Liu et al. 2018][ref:liu2018panet]), are
//!   pass lists: FPN's 1x1 lateral convs are the laterals, its top-down sum a
//!   pass whose steps add.
//!
//! [ref:lin2017fpn]: https://arxiv.org/abs/1612.03144
//! [ref:liu2018panet]: https://arxiv.org/abs/1803.01534

mod pyramid_fusion;
mod pyramid_levels;

pub use pyramid_fusion::*;
pub use pyramid_levels::*;
