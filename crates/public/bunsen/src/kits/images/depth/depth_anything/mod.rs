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
//! runs a clip through it window by window, or a stream a frame at a time.
//!
//! The model's parameter paths are the dense model's own; [`interop`] maps
//! `transformers`' names onto them
//! ([`depth_anything_rekey`](interop::transformers::depth_anything_rekey)), and
//! reads a checkpoint's `config.json` as the policy
//! ([`depth_anything_config_from_path`](interop::transformers::depth_anything_config_from_path));
//! and upstream Video Depth Anything's `.pth` names
//! ([`video_depth_anything_rekey`](interop::video_depth_anything::video_depth_anything_rekey)).
//!
//! ## Architecture
#![doc = architecture_doc!("depth_anything/summary")]
//!
#![doc = architecture_doc!("depth_anything/dpt")]
//!
#![doc = architecture_doc!("depth_anything/v1")]
//!
#![doc = architecture_doc!("depth_anything/v2")]
//!
#![doc = architecture_doc!("depth_anything/vda")]
//!
#![doc = architecture_doc!("depth_anything/policy")]
//!
#![doc = architecture_doc!("depth_anything/releases")]
//!
//! # Compatibility
//!
//! Missing today:
//!
//! * upstream Depth Anything V2's own checkpoints (`.pth`)
//!
//! [mp:dense_heads]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html
//! [mp:dense_heads/maps]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html#maps
//! [mp:dense_prediction_algebra]: https://zspacelabs.ai/bunsen/book/modelopedia/dense-algebra.html
//! [mp:depth_outputs]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html
//! [mp:depth_outputs/alignment]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html#alignment
//! [mp:depth_outputs/bounded]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html#bounded
//! [mp:depth_outputs/relu]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html#relu
//! [mp:depth_outputs/source]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html#source
//! [mp:depth_outputs/video]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html#video
//! [mp:dinov2/dinov2]: https://zspacelabs.ai/bunsen/book/modelopedia/f-dino.html#dinov2
//! [mp:frame_attention]: https://zspacelabs.ai/bunsen/book/modelopedia/d-frames.html
//! [mp:frame_attention/clips]: https://zspacelabs.ai/bunsen/book/modelopedia/d-frames.html#clips
//! [mp:frame_attention/stream]: https://zspacelabs.ai/bunsen/book/modelopedia/d-frames.html#stream
//! [mp:pyramid_fusion]: https://zspacelabs.ai/bunsen/book/modelopedia/d-pyramid.html
//! [mp:pyramid_fusion/reassemble]: https://zspacelabs.ai/bunsen/book/modelopedia/d-pyramid.html#reassemble
//! [mp:pyramid_fusion/refine]: https://zspacelabs.ai/bunsen/book/modelopedia/d-pyramid.html#refine
//! [ref:chen2025vda]: https://arxiv.org/abs/2501.12375
//! [ref:lin2017refinenet]: https://arxiv.org/abs/1611.06612
//! [ref:ranftl2020midas]: https://arxiv.org/abs/1907.01341
//! [ref:ranftl2021dpt]: https://arxiv.org/abs/2103.13413
//! [ref:yang2024dav1]: https://arxiv.org/abs/2401.10891
//! [ref:yang2024dav2]: https://arxiv.org/abs/2406.09414
#![doc = embed_doc_image::embed_image!("fig:depth_anything_policy", "doc/architecture/fig/depth_anything_policy.svg")]

pub mod interop;
pub mod pretrained;

mod contract;

pub use contract::*;

#[cfg(all(test, feature = "store"))]
mod toy_tests;
#[cfg(all(test, feature = "store"))]
mod video_toy_tests;
