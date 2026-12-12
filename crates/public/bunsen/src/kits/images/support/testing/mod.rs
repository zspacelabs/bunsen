//! Testing support for image kits: [`ImageToy`] and [`check_image_toy`] (the
//! `store` feature), a
//! toy model checked against its reference stage by stage, through the
//! [`ImageClassifier`](crate::kits::images::classification::driver::ImageClassifier)
//! seam every image kit implements.

#[cfg(feature = "store")]
mod image_toy;

#[cfg(feature = "store")]
pub use image_toy::*;
