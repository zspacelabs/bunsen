//! # Video Depth Anything in upstream's names
//!
//! An upstream Video Depth Anything checkpoint
//! (`depth-anything/Video-Depth-Anything-*` and
//! `depth-anything/Metric-Video-Depth-Anything-*`: `.pth` state dicts of the
//! repository's `VideoDepthAnything`) as the generic
//! [`DensePredictionModel`](crate::blocks::images::models::dense_prediction::DensePredictionModel)
//! of a [temporal](crate::kits::images::depth::depth_anything::DepthAnythingContractConfig::temporal)
//! policy. Upstream states no config file; the policy is the catalog's.
//!
//! - **Names:** [`video_depth_anything_rekey`], onto the dense model's paths:
//!   the `DINOv2` encoder (`pretrained.*`) by timm's
//!   [`vit_rekey`](crate::kits::images::classification::vit::interop::timm::vit_rekey),
//!   its fused `qkv` split first; the DPT head (`head.*`) and its four motion
//!   modules (`head.motion_modules.*`), each `GEGLU`'s fused `proj` split first
//!   ([`video_depth_anything_row_splits`]).
//! - **Dropped:** the mask token, the coarsest refine block's never-run first
//!   unit, and each motion module's position tables (`pos_encoder.pe`), which
//!   bunsen computes; the loader (feature `store`) checks each table against
//!   its own first (`check_video_depth_anything_tables`).
//! - **Loading** (feature `store`): `load_video_depth_anything_tensors`, and
//!   `load_video_depth_anything`, a resource set's checkpoint into a model it
//!   builds.

#[cfg(feature = "store")]
mod tables;
#[cfg(feature = "store")]
mod weights;
#[cfg(feature = "store")]
pub use tables::*;
#[cfg(feature = "store")]
pub use weights::*;

mod rekey;

pub use rekey::*;

#[cfg(test)]
mod tests;
