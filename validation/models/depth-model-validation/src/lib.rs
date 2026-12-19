//! # Depth estimation model validation
//!
//! bunsen's `kits::images::depth` kits held to independent references, on
//! `bunsen-test-images`' photos and clip: the `yolo_depth` kit against the
//! `ultralytics` package, the `depth_anything` kit against `transformers`
//! (Depth Anything V2) and upstream Video-Depth-Anything (its clips). By
//! the group of the model each kit builds, then by family (the kit):
//!
//! - [`dense_prediction`] (`yolo_depth`, `depth_anything`).
//!
//! A test's path is its group, its family, then its check and row
//! (`dense_prediction::yolo_depth::models::ultralytics::yolo26n_depth`); `cargo
//! validate run --select depth::dense_prediction::yolo_depth` runs one family's
//! tests (`validation/README.md`).

use validation_support::concat_rows;

pub mod dense_prediction;
pub mod map_checks;

/// Every family's rows with committed fixtures: what the fixture plan
/// covers (`depth-fixture-plan`).
pub const ROWS: &[&str] = &concat_rows::<
    {
        dense_prediction::yolo_depth::ROWS.len()
            + dense_prediction::depth_anything::ROWS.len()
            + dense_prediction::depth_anything::video::ROWS.len()
    },
>(&[
    dense_prediction::yolo_depth::ROWS,
    dense_prediction::depth_anything::ROWS,
    dense_prediction::depth_anything::video::ROWS,
]);
