//! # YOLO depth estimators
//!
//! The depth estimators of Ultralytics' YOLO releases: `YOLO26`'s
//! (`yolo26n-depth` to `yolo26x-depth`), each pixel's depth in metres. The kit
//! is a preview: its policy and its names may change until its rows are
//! validated.
//!
//! # The model
//!
//! A YOLO depth estimator is the generic dense model,
//! [`DensePredictionModel`](crate::blocks::images::models::dense_prediction::DensePredictionModel):
//! the kit has no model type of its own.
//! [`YoloDepthEstimatorContractConfig`] is the policy: a generation's depth
//! table at a scale, lowered to the dense model's structure. Its backbone and
//! fusion are the YOLO detector's; its head a
//! [`FusedDenseHead`](crate::blocks::images::models::dense_prediction::FusedDenseHead):
//! a feature pyramid network of its own, then a depth
//! [`PyramidMapHead`](crate::blocks::images::heads::PyramidMapHead) at stride
//! 4, ending in a calibrated `exp`
//! ([`MapExpAffine2d`](crate::blocks::maps::MapExpAffine2d)). The depth
//! driver ([`depth::driver`](crate::kits::images::depth::driver)) brings its
//! map back to each source image.
//!
//! The model's parameter paths are the dense model's own; [`interop`] maps
//! the release files' names onto them
//! ([`yolo_depth_estimator_rekey`](interop::ultralytics::yolo_depth_estimator_rekey)).
//!
//! The release files are AGPL-3.0; bunsen ships none of them.
//!
//! ## Architecture
#![doc = architecture_doc!("yolo/summary")]
//!
//! See [YOLO][mp:yolo] for the rest: the YOLO generations as one policy, the
//! scale rule, and the depth estimator beside the other tasks over one body:
//! the detector's, read by a fused head.
//!
//! [mp:dense_heads]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html
//! [mp:map_algebra]: https://zspacelabs.ai/bunsen/book/modelopedia/d-maps.html
//! [mp:pyramid_fusion]: https://zspacelabs.ai/bunsen/book/modelopedia/d-pyramid.html
//! [mp:yolo]: https://zspacelabs.ai/bunsen/book/modelopedia/f-yolo.html

pub mod interop;
pub mod pretrained;

mod contract;

pub use contract::*;

#[cfg(all(test, feature = "store"))]
mod toy_tests;
