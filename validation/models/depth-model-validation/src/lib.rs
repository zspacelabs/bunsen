//! # Depth estimation model validation
//!
//! bunsen's `kits::images::depth` kits held to independent references, against
//! the `ultralytics` package, on `bunsen-test-images`' photos: by the group of
//! the model each kit builds, then by family (the kit):
//!
//! - [`dense_prediction`] (`yolo_depth`).
//!
//! A test's path is its group, its family, then its check and row
//! (`dense_prediction::yolo_depth::models::ultralytics::yolo26n_depth`); `cargo
//! validate run --select depth::dense_prediction::yolo_depth` runs one family's
//! tests (`validation/README.md`).

pub mod dense_prediction;
