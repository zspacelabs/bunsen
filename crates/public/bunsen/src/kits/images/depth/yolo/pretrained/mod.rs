//! # Pretrained YOLO depth estimators
//!
//! From a model's name to a loaded model, through the data layer's
//! pretrained machinery ([`data::pretrained`](crate::data::pretrained)).
//! The prefab map is always here: a geometry needs no features. The
//! providers, the hook and the factory need the `store` and `cache`
//! features, both default. Fetching a checkpoint needs `fetch`.
//!
//! The geometries are [`YoloDepthEstimatorContractConfig`]'s prefabs, by the
//! release files' names (`yolo26n-depth` to `yolo26x-depth`). The
//! checkpoints are the built-in catalog's builds of
//! [`YOLO_DEPTH_CATALOG_CONTRACT`] in its `ultralytics` namespace: the
//! `ultralytics/assets` release `v8.4.0` files, fetched from the release,
//! each pinned by its digest and stating its geometry and eval transform (a
//! stretch to 768).
//!
//! [`default_yolo_depth_factory`] is the index, and
//! [`YoloDepthEstimatorConstructConfig`] its hook: it builds the model, reads
//! the release file into it with
//! [`load_yolo_depth_estimator`](super::interop::ultralytics::load_yolo_depth_estimator),
//! and reads the build's
//! [`ImageModelCard`](crate::kits::images::support::card::ImageModelCard),
//! with its depth data. The loaded handle is an
//! [`ImageModelConstruct`](crate::kits::images::support::card::ImageModelConstruct)
//! of a
//! [`DensePredictionModel`](crate::blocks::images::models::dense_prediction::DensePredictionModel).
//! Their license is AGPL-3.0, and the rows say so.
//!
//! [`YoloDepthEstimatorContractConfig`]: super::YoloDepthEstimatorContractConfig

#[cfg(feature = "store")]
mod construct;
mod prefabs;
#[cfg(feature = "store")]
mod providers;

#[cfg(feature = "store")]
pub use construct::*;
#[cfg(feature = "store")]
pub use providers::*;
