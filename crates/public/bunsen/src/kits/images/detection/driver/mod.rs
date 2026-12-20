//! # The object-detection driver
//!
//! What every dense detector shares, whatever its kit. A detector is an
//! [`ImageDensePredictor`](crate::kits::images::support::dense::ImageDensePredictor);
//! its card's [`ImageDetectionCard`](crate::kits::images::support::card::ImageDetectionCard)
//! names its box and class sets and says how they decode and select.
//!
//! - [`try_detect`]: a batch of model inputs, with each image's
//!   [`ImageGeometry`](crate::kits::images::support::transform::ImageGeometry),
//!   to its [`Detection`]s: the box maps decoded
//!   ([`try_decode_boxes`](crate::ops::images::boxes::try_decode_boxes)), the
//!   class maps through a sigmoid, the selection on the device
//!   ([`try_select_boxes`](crate::ops::images::boxes::try_select_boxes)), and
//!   each box mapped back to its source image and named by the card's labels.
//!   Under a mode with mask sets, each detection also carries its
//!   [`InstanceMask`]: its point's mask coefficients over the image's
//!   prototypes
//!   ([`assemble_masks`](crate::ops::images::masks::assemble_masks)), in the
//!   input's pixels; detections whose masks are empty are dropped.
//! - `try_detect_files` (feature `images`): image files through the card's eval
//!   transform, one at a time (a letterbox makes each its own size), to their
//!   detections.

mod detect;
#[cfg(feature = "images")]
mod detect_files;
mod mask;
#[cfg(feature = "testing")]
pub mod testing;

pub use detect::*;
#[cfg(feature = "images")]
pub use detect_files::*;
pub use mask::*;
