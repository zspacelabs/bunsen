//! # Object detection model validation
//!
//! bunsen's `kits::images::detection` kits held to independent references,
//! against the `ultralytics` package, on `bunsen-test-images`' photos: by the
//! group of the model each kit builds, then by family (the kit):
//!
//! - [`dense_prediction`] (`yolo_det`).
//!
//! A test's path is its group, its family, then its check and row
//! (`dense_prediction::yolo_det::models::ultralytics::yolo26n`); `cargo
//! validate run --select detection::dense_prediction::yolo_det` runs one
//! family's tests (`validation/README.md`).

pub mod dense_prediction;
