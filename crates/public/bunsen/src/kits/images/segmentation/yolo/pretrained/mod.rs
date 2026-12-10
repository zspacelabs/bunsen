//! # Pretrained YOLO semantic segmenters
//!
//! From a model's name to a loaded model, through the data layer's
//! pretrained machinery ([`data::pretrained`](crate::data::pretrained)). The
//! hook needs the `store` and `cache` features, both default.
//!
//! [`YoloSemanticSegmenterConstructConfig`] is the kit's hook: it builds the
//! model, reads the release file into it with
//! [`load_yolo_semantic_segmenter`](super::interop::ultralytics::load_yolo_semantic_segmenter),
//! and reads the build's
//! [`ImageModelCard`](crate::kits::images::support::card::ImageModelCard),
//! with its labels and its segmentation data. The loaded handle is an
//! [`ImageModelConstruct`](crate::kits::images::support::card::ImageModelConstruct)
//! of a
//! [`DensePredictionModel`](crate::blocks::images::models::dense_prediction::DensePredictionModel).
//! Their license is AGPL-3.0.

#[cfg(feature = "store")]
mod construct;
mod providers;

#[cfg(feature = "store")]
pub use construct::*;
pub use providers::*;
