//! Testing support for image kits.
//!
//! - [`ImageToy`] and [`assert_image_toy`] (the `store` feature): a toy model
//!   checked against its reference stage by stage, through the
//!   [`ImageClassifier`](crate::kits::images::classification::driver::ImageClassifier)
//!   seam every image kit implements.
//! - [`DenseToy`] (the `store` feature): a toy dense model, every parameter
//!   loaded, its backbone's taps and fused levels checked against its
//!   reference; a kit's test checks its own heads after.
//! - [`toy_letterbox_transform`] and [`write_toy_images`]: a toy card's
//!   transform, and image files to run a driver's file pathway on.

mod dense_toy;
#[cfg(feature = "store")]
mod image_toy;

pub use dense_toy::*;
#[cfg(feature = "store")]
pub use image_toy::*;
