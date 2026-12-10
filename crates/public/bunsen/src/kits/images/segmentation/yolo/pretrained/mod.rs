//! # Pretrained YOLO semantic segmenters
//!
//! From a model's name to a loaded model, through the data layer's
//! pretrained machinery ([`data::pretrained`](crate::data::pretrained)).
//! The prefab map is always here: a geometry needs no features. The
//! providers, the hook and the factory need the `store` and `cache`
//! features, both default. Fetching a checkpoint needs `fetch`.
//!
//! The geometries are [`YoloSemanticSegmenterContractConfig`]'s prefabs, by
//! the release files' names (`yolo26n-sem` to `yolo26x-sem`), each with
//! Cityscapes' 19 classes. The checkpoints are the built-in catalog's builds
//! of [`YOLO_SEM_CATALOG_CONTRACT`] in its `ultralytics` namespace: the
//! `ultralytics/assets` release `v8.4.0` files, fetched from the release,
//! each pinned by its digest and stating its geometry and eval transform (a
//! letterbox to 1024); each file carries its class names, which the hook
//! reads.
//!
//! [`default_yolo_sem_factory`] is the index, and
//! [`YoloSemanticSegmenterConstructConfig`] its hook: it builds the
//! model, reads the release file into it with
//! [`load_yolo_semantic_segmenter`](super::interop::ultralytics::load_yolo_semantic_segmenter),
//! and reads the build's
//! [`ImageModelCard`](crate::kits::images::support::card::ImageModelCard),
//! with its labels and its segmentation data. The loaded handle is an
//! [`ImageModelConstruct`](crate::kits::images::support::card::ImageModelConstruct)
//! of a
//! [`DensePredictionModel`](crate::blocks::images::models::dense_prediction::DensePredictionModel).
//! Their license is AGPL-3.0, and the rows say so.
//!
//! [`YoloSemanticSegmenterContractConfig`]: super::YoloSemanticSegmenterContractConfig

#[cfg(feature = "store")]
mod construct;
mod prefabs;
#[cfg(feature = "store")]
mod providers;

#[cfg(feature = "store")]
pub use construct::*;
#[cfg(feature = "store")]
pub use providers::*;
