//! # YOLO semantic segmenters
//!
//! The semantic segmenters of Ultralytics' YOLO releases: `YOLO26`'s
//! (`yolo26n-sem` to `yolo26x-sem`), trained on Cityscapes' 19 classes. The
//! kit is a preview: its policy and its names may change until its rows are
//! validated.
//!
//! # The model
//!
//! A YOLO semantic segmenter is the generic dense model,
//! [`DensePredictionModel`](crate::blocks::images::models::dense_prediction::DensePredictionModel):
//! the kit has no model type of its own.
//! [`YoloSemanticSegmenterContractConfig`] is the policy: a generation's
//! semantic table at a scale, lowered to the dense model's structure. Its
//! backbone is the YOLO detector's; its fusion the detector's top-down
//! [`PyramidFusion`](crate::blocks::images::pyramid::PyramidFusion) pass
//! alone; its head a class-logit
//! [`PyramidMapHead`](crate::blocks::images::heads::PyramidMapHead) on the
//! finest level. The segmentation driver
//! ([`segmentation::driver`](crate::kits::images::segmentation::driver))
//! turns its logits into a class per source pixel.
//!
//! The model's parameter paths are the dense model's own; [`interop`] maps
//! the release files' names onto them
//! ([`yolo_semantic_segmenter_rekey`](interop::ultralytics::yolo_semantic_segmenter_rekey)).
//!
//! The release files are AGPL-3.0; bunsen ships none of them.

pub mod interop;
pub mod pretrained;

mod contract;

pub use contract::*;

#[cfg(all(test, feature = "store"))]
mod toy_tests;
