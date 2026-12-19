//! # Depth Anything
//!
//! Depth Anything V2's depth estimators
//! ([Yang et al. 2024][ref:yang2024dav2]), as `transformers` publishes them
//! (`depth-anything/Depth-Anything-V2-{Small,Base,Large}-hf`, and the metric
//! `depth-anything/Depth-Anything-V2-Metric-{Indoor,Outdoor}-{Small,Base,
//! Large}-hf`): each pixel's relative inverse depth (near large), or its depth
//! in metres, from a `DINOv2` vision encoder under DPT's neck and head
//! ([Ranftl et al. 2021][ref:ranftl2021dpt]); and Video Depth Anything
//! ([Chen et al. 2025][ref:chen2025vda]), the same model with frame
//! attention in its fusion, over clips of frames, as upstream publishes it
//! (`depth-anything/Video-Depth-Anything-{Small,Base,Large}`, and the metric
//! `depth-anything/Metric-Video-Depth-Anything-{Small,Base,Large}`, whose
//! `ReLU` head gives metres). The kit is a preview: its policy and its names
//! may change until its rows are validated.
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
//! A [temporal](DepthAnythingContractConfig::temporal) policy
//! ([`DepthAnythingTemporalConfig`]) is Video Depth Anything's: four frame
//! attentions in the fusion, over clips of
//! [`VIDEO_DEPTH_ANYTHING_FRAMES`] frames. Its batch is clips of that many
//! images, clip by clip, and the model states the window
//! ([`try_frames`](crate::blocks::images::models::dense_prediction::DensePredictionMeta::try_frames)).
//! [`forward_chunked`](crate::blocks::images::models::dense_prediction::DensePredictionModel::forward_chunked)
//! runs its backbone, reassemble and head a few frames at a time
//! ([`VIDEO_DEPTH_ANYTHING_FRAME_CHUNK`] by default) and its fusion whole,
//! as upstream does to fit a window of a large model in memory. The video
//! depth driver ([`depth::driver::video`](crate::kits::images::depth::driver::video))
//! runs a clip through it window by window.
//!
//! The model's parameter paths are the dense model's own; [`interop`] maps
//! `transformers`' names onto them
//! ([`depth_anything_rekey`](interop::transformers::depth_anything_rekey)), and
//! reads a checkpoint's `config.json` as the policy
//! ([`depth_anything_config_from_path`](interop::transformers::depth_anything_config_from_path));
//! and upstream Video Depth Anything's `.pth` names
//! ([`video_depth_anything_rekey`](interop::video_depth_anything::video_depth_anything_rekey)).
//!
//! # Compatibility
//!
//! Missing today:
//!
//! * upstream Depth Anything V2's own checkpoints (`.pth`)
//! * Video Depth Anything's streaming mode
//!
//! [ref:chen2025vda]: https://arxiv.org/abs/2501.12375
//! [ref:ranftl2021dpt]: https://arxiv.org/abs/2103.13413
//! [ref:yang2024dav2]: https://arxiv.org/abs/2406.09414

pub mod interop;
pub mod pretrained;

mod contract;

pub use contract::*;

#[cfg(all(test, feature = "store"))]
mod toy_tests;
#[cfg(all(test, feature = "store"))]
mod video_toy_tests;
