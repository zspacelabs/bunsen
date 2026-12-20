//! # Dense heads
//!
//! Heads that read a feature pyramid and return maps, for a decoder outside
//! the model to turn into predictions.
//!
//! - [`PyramidTowerHead`]: named tower sets. Each set runs its own tower (a
//!   [`MapSeq2d`](crate::blocks::maps::MapSeq2d) that keeps its level's
//!   resolution) on each level, with no weights shared across levels, and
//!   returns a raw map per level. A detector's head is a box set and a class
//!   set; mask coefficients, keypoints and objectness are further sets.
//! - [`PyramidMapHead`]: one map. The coarser levels collapse into the finest
//!   (each refined by its own steps, upsampled exactly by a [`PyramidResample`]
//!   and added); optional steps follow, then stages ([`PyramidMapStage`]), each
//!   a resample and steps at its resolution. A stage's resample is an exact
//!   upsample (nearest, a whole-factor interpolation, or a transposed conv) or
//!   a resize to the input image's size, which the head's forward is given. An
//!   instance-segmenting detector's mask prototypes are one; so is a depth
//!   head, whose last step can be an exponentiated affine ([`MapExpAffine2d`]),
//!   behind a [`PyramidFusion`] of its own (a feature pyramid network: laterals
//!   and a top-down sum) as a [`FusedDenseHead`].
//!
//! [`PyramidFusion`]: crate::blocks::images::pyramid::PyramidFusion
//! [`PyramidResample`]: crate::blocks::images::pyramid::PyramidResample
//! [`FusedDenseHead`]: crate::blocks::images::models::dense_prediction::FusedDenseHead
//! [`MapExpAffine2d`]: crate::blocks::maps::MapExpAffine2d
//!
//! ## Discussion
//!
//! - A decoupled anchor-free detection head (FCOS, [Tian et al.
//!   2019][ref:tian2019fcos]) is a box set and a class set. Towers shared
//!   across levels, and a shared stem before the sets, are not modelled yet.
//! - DPT's depth head ([Ranftl et al. 2021][ref:ranftl2021dpt]) is a map head
//!   over the fusion's finest level, without `pre`, of two stages: a x2
//!   bilinear corner-aligned interpolation (the finest fusion block's upsample)
//!   and a `3x3` conv to half the width; a resize to the input's size
//!   (bilinear, corner-aligned) and a `3x3` conv with `ReLU`, then a `1x1` conv
//!   to one channel and its output activation: `ReLU` for relative depth; for
//!   metric depth a `Sigmoid`, then a fixed scale by the largest depth
//!   ([`MapScale2d`](crate::blocks::maps::MapScale2d)).
//!
//! [ref:ranftl2021dpt]: https://arxiv.org/abs/2103.13413
//! [ref:tian2019fcos]: https://arxiv.org/abs/1904.01355

mod pyramid_map_head;
mod pyramid_tower_head;

pub use pyramid_map_head::*;
pub use pyramid_tower_head::*;
