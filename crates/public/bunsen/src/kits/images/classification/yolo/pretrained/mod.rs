//! # Pretrained YOLO classifiers
//!
//! From a model's name to a loaded model, through the data layer's
//! pretrained machinery ([`data::pretrained`](crate::data::pretrained)).
//! The prefab map is always here: a geometry needs no features. The
//! providers, the hook and the factory need the `store` and `cache`
//! features, both default. Fetching a checkpoint needs `fetch`.
//!
//! The geometries are [`YoloClassifierContractConfig`]'s prefabs, by the
//! release files' names (`yolov8n-cls` to `yolo26x-cls`: the `YOLOv8`, `YOLO11`
//! and `YOLO26` generations), each with 1000 classes. The checkpoints are the
//! built-in catalog's builds of [`YOLO_CLS_CATALOG_CONTRACT`] in its
//! `ultralytics` namespace: the `ultralytics/assets` release `v8.4.0` files,
//! fetched from the release, each pinned by its digest and stating its
//! geometry, binding `ImageNet`-1k's labels. Their license is AGPL-3.0, and the
//! rows say so.
//!
//! [`default_yolo_cls_factory`] is the index, and
//! [`YoloClassifierConstructConfig`] its hook: it builds the model, reads the
//! release file into it with
//! [`load_yolo_classifier`](super::interop::ultralytics::load_yolo_classifier),
//! and reads the build's
//! [`ImageModelCard`](crate::kits::images::support::card::ImageModelCard).
//! The loaded handle is an
//! [`ImageModelConstruct`](crate::kits::images::support::card::ImageModelConstruct)
//! of a
//! [`ConvNetModel`](crate::blocks::images::models::conv_net::ConvNetModel).
//!
//! [`YoloClassifierContractConfig`]: super::YoloClassifierContractConfig

#[cfg(feature = "store")]
mod construct;
mod prefabs;
#[cfg(feature = "store")]
mod providers;

#[cfg(feature = "store")]
pub use construct::*;
#[cfg(feature = "store")]
pub use providers::*;
