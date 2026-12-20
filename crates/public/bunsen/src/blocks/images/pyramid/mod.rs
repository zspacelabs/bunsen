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
//!   (an aggregation). A step's optional *carry* steps run on the resampled
//!   carried level, at this level's resolution, before the merge. Optional
//!   *laterals*, one sequence of steps per level, run before the passes. It
//!   returns as many levels as it reads, at their resolutions.
//! - [`PyramidReassemble`]: maps made into levels, one level per map: each
//!   projected, then resampled to its level's resolution (a transposed conv, a
//!   strided conv, or none). Maps of one resolution (a vision transformer's
//!   layers) become a pyramid; its [`stride
//!   scales`](PyramidReassembleMeta::try_stride_scales) are exact rationals.
//!
//! ## Discussion
//!
//! - A feature pyramid network's top-down path, and a path-aggregation
//!   network's top-down then bottom-up paths (FPN, [Lin et al.
//!   2017][ref:lin2017fpn]; `PANet`, [Liu et al. 2018][ref:liu2018panet]), are
//!   pass lists: FPN's 1x1 lateral convs are the laterals, its top-down sum a
//!   pass whose steps add.
//! - DPT's reassemble stage ([Ranftl et al. 2021][ref:ranftl2021dpt]), after
//!   its tokens become maps, is a reassemble: per tapped layer a `1x1`
//!   projection, then a x4 or x2 transposed conv, none, or a `3x3` stride-2
//!   conv padded 1.
//! - DPT's fusion (its `RefineNet`-style feature fusion blocks) is a laterals
//!   list and one top-down pass whose steps add. Each level's lateral is its
//!   `3x3` bias-free projection to the fusion width, then (but for the
//!   coarsest) the fusion block's first residual conv unit; a residual conv
//!   unit (`ReLU`, `3x3` conv, `ReLU`, `3x3` conv, plus its input) is a
//!   [`Residual`](crate::blocks::maps::MapStep2dConfig::Residual) of two
//!   [`PreActConv`](crate::blocks::maps::MapStep2dConfig::PreActConv)s. A step
//!   resizes the carried level to its neighbour's size (bilinear,
//!   corner-aligned), adds, and fuses: the second residual conv unit, then the
//!   block's `1x1` out-conv. The coarsest block, which merges nothing, is its
//!   level's lateral: the projection, the second unit, the out-conv. DPT
//!   applies the out-conv after the interpolation; a `1x1` conv commutes with a
//!   bilinear interpolation (its weights sum to 1), so the two orders differ by
//!   rounding. The finest block's x2 upsample is the head's.
//!
//! ## Architecture
#![doc = architecture_doc!("pyramid_fusion/summary")]
//!
#![doc = architecture_doc!("pyramid_fusion/levels")]
//!
#![doc = architecture_doc!("pyramid_fusion/passes")]
//!
#![doc = architecture_doc!("pyramid_fusion/merges")]
//!
#![doc = architecture_doc!("pyramid_fusion/resamples")]
//!
#![doc = architecture_doc!("pyramid_fusion/necks")]
//!
#![doc = architecture_doc!("pyramid_fusion/reassemble")]
//!
#![doc = architecture_doc!("pyramid_fusion/refine")]
//!
//! [mp:dense_heads/fused]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html#fused
//! [mp:dense_heads/maps]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html#maps
//! [mp:dense_prediction_algebra/strides]: https://zspacelabs.ai/bunsen/book/modelopedia/dense-algebra.html#strides
//! [mp:frame_attention/clips]: https://zspacelabs.ai/bunsen/book/modelopedia/d-frames.html#clips
//! [mp:map_algebra]: https://zspacelabs.ai/bunsen/book/modelopedia/d-maps.html
//! [ref:chen2025vda]: https://arxiv.org/abs/2501.12375
//! [ref:lin2017fpn]: https://arxiv.org/abs/1612.03144
//! [ref:lin2017refinenet]: https://arxiv.org/abs/1611.06612
//! [ref:liu2018panet]: https://arxiv.org/abs/1803.01534
//! [ref:ranftl2021dpt]: https://arxiv.org/abs/2103.13413
#![doc = embed_doc_image::embed_image!("fig:dpt_refine", "doc/architecture/fig/dpt_refine.svg")]
#![doc = embed_doc_image::embed_image!("fig:pyramid_passes", "doc/architecture/fig/pyramid_passes.svg")]

mod pyramid_fusion;
mod pyramid_levels;
mod pyramid_reassemble;

pub use pyramid_fusion::*;
pub use pyramid_levels::*;
pub use pyramid_reassemble::*;
