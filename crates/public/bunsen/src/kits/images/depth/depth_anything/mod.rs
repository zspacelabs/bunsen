//! # Depth Anything
//!
//! Depth Anything V2's depth estimators
//! ([Yang et al. 2024][ref:yang2024dav2]), as `transformers` publishes them
//! (`depth-anything/Depth-Anything-V2-{Small,Base,Large}-hf`): each pixel's
//! relative inverse depth (near large), from a `DINOv2` vision encoder under
//! DPT's neck and head ([Ranftl et al. 2021][ref:ranftl2021dpt]). The kit is a
//! preview: its policy and its names may change until its rows are validated.
//!
//! # The model
//!
//! A Depth Anything model is the generic dense model,
//! [`DensePredictionModel`](crate::blocks::images::models::dense_prediction::DensePredictionModel):
//! the kit has no model type of its own.
//! [`DepthAnythingContractConfig`] is the policy: the image kits' shared `ViT`
//! policy for its encoder
//! ([`ViTContractConfig`](crate::kits::images::support::vit::ViTContractConfig)),
//! the encoder layers it taps, and the neck's and the head's widths, lowered
//! to the dense model's structure. Its backbone is the vision encoder at any
//! multiple of its patch, its taps normed; the reassemble makes a pyramid of
//! the taps; the fusion and the head are DPT's. The depth driver
//! ([`depth::driver`](crate::kits::images::depth::driver)) brings its map
//! back to each source image.
//!
//! The model's parameter paths are the dense model's own; [`interop`] maps
//! `transformers`' names onto them
//! ([`depth_anything_rekey`](interop::transformers::depth_anything_rekey)), and
//! reads a checkpoint's `config.json` as the policy
//! ([`depth_anything_config_from_path`](interop::transformers::depth_anything_config_from_path)).
//!
//! # Compatibility
//!
//! Missing today:
//!
//! * the metric heads (`Depth-Anything-V2-Metric-*`): their sigmoid times
//!   `max_depth` is read into the policy ([`DepthAnythingOutput::Metric`]) and
//!   refused by its lowering, as no map step scales by a constant
//! * upstream's own checkpoints (`.pth`) and Video Depth Anything
//!
//! [ref:ranftl2021dpt]: https://arxiv.org/abs/2103.13413
//! [ref:yang2024dav2]: https://arxiv.org/abs/2406.09414

pub mod interop;
pub mod pretrained;

mod contract;

pub use contract::*;

#[cfg(all(test, feature = "store"))]
mod toy_tests;
