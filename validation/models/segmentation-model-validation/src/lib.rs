//! # Semantic segmentation model validation
//!
//! bunsen's `kits::images::segmentation` kits held to independent references,
//! against the `ultralytics` package, on `bunsen-test-images`' photos: by the
//! group of the model each kit builds, then by family (the kit):
//!
//! - [`dense_prediction`] (`yolo_sem`).
//!
//! A test's path is its group, its family, then its check and row
//! (`dense_prediction::yolo_sem::models::ultralytics::yolo26n_sem`); `cargo
//! validate run --select segmentation::dense_prediction::yolo_sem` runs one
//! family's tests (`validation/README.md`).

pub mod dense_prediction;
