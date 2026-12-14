//! # The semantic-segmentation driver
//!
//! What every semantic segmenter shares, whatever its kit. A segmenter is an
//! [`ImageDensePredictor`](crate::kits::images::support::dense::ImageDensePredictor);
//! its card's [`ImageSegmentationCard`](crate::kits::images::support::card::ImageSegmentationCard)
//! names its class-logit set.
//!
//! - [`try_segment`]: a batch of model inputs, with each image's
//!   [`ImageGeometry`](crate::kits::images::support::transform::ImageGeometry),
//!   to a [`ClassMap`] per source image: the logits resized to the input, cut
//!   to the image, resized to the source, arg-maxed
//!   ([`try_class_map`](crate::ops::images::class_maps::try_class_map)).
//! - `try_segment_files` (feature `images`): image files through the card's
//!   eval transform, one at a time (a letterbox makes each its own size), to
//!   their class maps.

mod segment;
#[cfg(feature = "images")]
mod segment_files;
#[cfg(feature = "testing")]
pub mod testing;

pub use segment::*;
#[cfg(feature = "images")]
pub use segment_files::*;
