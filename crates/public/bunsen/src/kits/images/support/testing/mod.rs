//! Testing support for image kits: [`ImageToy`] and [`check_image_toy`] (the
//! `store` feature), a
//! toy model checked against its reference stage by stage, through the
//! [`ImageClassifier`](crate::kits::images::classification::driver::ImageClassifier)
//! seam every image kit implements; and the prefab checks every kit runs
//! ([`assert_prefab_stages`], [`assert_prefabs_lower`]).

#[cfg(feature = "store")]
mod image_toy;
mod prefab_tables;

#[cfg(feature = "store")]
pub use image_toy::*;
pub use prefab_tables::*;
