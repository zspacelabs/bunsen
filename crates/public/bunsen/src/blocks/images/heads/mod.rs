//! # Dense heads
//!
//! Heads that read a feature pyramid and return maps, one per level, for a
//! decoder outside the model to turn into predictions.
//!
//! - [`PyramidTowerHead`]: named tower sets. Each set runs its own tower (a
//!   [`MapSeq2d`](crate::blocks::maps::MapSeq2d) that keeps its level's
//!   resolution) on each level, with no weights shared across levels, and
//!   returns a raw map per level. A detector's head is a box set and a class
//!   set; masks, keypoints and objectness are further sets.
//!
//! ## Discussion
//!
//! - A decoupled anchor-free detection head (FCOS, [arXiv:1904.01355](https://arxiv.org/abs/1904.01355))
//!   is a box set and a class set. Towers shared across levels, and a shared
//!   stem before the sets, are not modelled yet.

mod pyramid_tower_head;

pub use pyramid_tower_head::*;
