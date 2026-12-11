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
//! - [`PyramidMapHead`]: one map. An optional fusion of its own runs over the
//!   levels first (a [`PyramidFusion`]: laterals and a top-down sum make a
//!   feature pyramid network); the coarser levels merge into the finest (each
//!   through its own steps, upsampled by nearest and added); steps, an optional
//!   exact upsample (nearest, a whole-factor interpolation, or a transposed
//!   conv) and steps follow. An instance-segmenting detector's mask prototypes
//!   are one; so is a depth head, whose last step can be an exponentiated
//!   affine ([`MapExpAffine2d`]).
//!
//! [`PyramidFusion`]: crate::blocks::images::pyramid::PyramidFusion
//! [`MapExpAffine2d`]: crate::blocks::maps::MapExpAffine2d
//!
//! ## Discussion
//!
//! - A decoupled anchor-free detection head (FCOS, [Tian et al.
//!   2019][ref:tian2019fcos]) is a box set and a class set. Towers shared
//!   across levels, and a shared stem before the sets, are not modelled yet.
//!
//! [ref:tian2019fcos]: https://arxiv.org/abs/1904.01355

mod pyramid_map_head;
mod pyramid_tower_head;

pub use pyramid_map_head::*;
pub use pyramid_tower_head::*;
