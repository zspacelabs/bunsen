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

mod estimate;
#[cfg(feature = "images")]
mod estimate_files;
#[cfg(feature = "testing")]
pub mod testing;
pub mod video;

pub use estimate::*;
#[cfg(feature = "images")]
pub use estimate_files::*;
