//! # The depth-estimation driver
//!
//! What every depth model shares, whatever its kit. A depth model is an
//! [`ImageDensePredictor`](crate::kits::images::support::dense::ImageDensePredictor);
//! its card's [`ImageDepthCard`](crate::kits::images::support::card::ImageDepthCard)
//! names its depth set, the kind of depth it holds
//! ([`DepthKind`](crate::kits::images::support::card::DepthKind): metres, or a
//! relative inverse depth, near large), and how its reference resizes it to
//! the source (bilinear or bicubic, corner-aligned or half-pixel).
//!
//! - [`try_estimate_depth`]: a batch of model inputs, with each image's
//!   [`ImageGeometry`](crate::kits::images::support::transform::ImageGeometry),
//!   to a [`DepthMap`] per source image: the model's map resized to the input,
//!   cut to the image, resized to the source
//!   ([`try_maps_to_source`](crate::ops::images::source_maps::try_maps_to_source)).
//! - `try_estimate_depth_files` (feature `images`): image files through the
//!   card's eval transform, one at a time, to their depth maps.
//! - [`video`]: a video depth model's windowed inference over a clip, or its
//!   streaming a frame at a time, to a depth map per frame.
//!
//! ## Architecture
#![doc = architecture_doc!("depth_outputs/summary")]
//!
#![doc = architecture_doc!("depth_outputs/kinds")]
//!
#![doc = architecture_doc!("depth_outputs/alignment")]
//!
#![doc = architecture_doc!("depth_outputs/exp")]
//!
#![doc = architecture_doc!("depth_outputs/bounded")]
//!
#![doc = architecture_doc!("depth_outputs/relu")]
//!
#![doc = architecture_doc!("depth_outputs/source")]
//!
#![doc = architecture_doc!("depth_outputs/video")]
//!
//! [mp:class_maps/source]: https://zspacelabs.ai/bunsen/book/modelopedia/d-classmaps.html#source
//! [mp:dense_heads/fused]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html#fused
//! [mp:dense_heads/maps]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html#maps
//! [mp:depth_outputs/alignment]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html#alignment
//! [mp:depth_outputs/video]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html#video
//! [mp:frame_attention]: https://zspacelabs.ai/bunsen/book/modelopedia/d-frames.html
//! [mp:frame_attention/stream]: https://zspacelabs.ai/bunsen/book/modelopedia/d-frames.html#stream
//! [mp:map_algebra/tails]: https://zspacelabs.ai/bunsen/book/modelopedia/d-maps.html#tails
//! [ref:chen2025vda]: https://arxiv.org/abs/2501.12375
//! [ref:ranftl2020midas]: https://arxiv.org/abs/1907.01341
//! [ref:yang2024dav2]: https://arxiv.org/abs/2406.09414
#![doc = embed_doc_image::embed_image!("fig:depth_tails", "doc/architecture/fig/depth_tails.svg")]
#![doc = embed_doc_image::embed_image!("fig:depth_windows", "doc/architecture/fig/depth_windows.svg")]

mod estimate;
#[cfg(feature = "images")]
mod estimate_files;
#[cfg(feature = "testing")]
pub mod testing;
pub mod video;

pub use estimate::*;
#[cfg(feature = "images")]
pub use estimate_files::*;
