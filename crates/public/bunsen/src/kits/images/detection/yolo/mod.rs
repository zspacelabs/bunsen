//! # YOLO detectors
//!
//! The object detectors of Ultralytics' YOLO releases, with the checkpoints
//! they publish: `YOLOv8`'s (`yolov8n` to `yolov8x`), `YOLO11`'s (`yolo11n`
//! to `yolo11x`) and `YOLO26`'s (`yolo26n` to `yolo26x`), trained on COCO's
//! 80 classes. A `YOLO26` detector has two modes: top-k on its second tower
//! copy (the default) and suppression on its first. The kit is a preview:
//! its policy and its names may change until its rows are validated.
//!
//! [`pretrained`] names the released builds, by the release files' names;
//! each states its [`YoloDetectorContractConfig`].
//!
//! # The model
//!
//! A YOLO detector is the generic dense model,
//! [`DensePredictionModel`](crate::blocks::images::models::dense_prediction::DensePredictionModel):
//! the kit has no model type of its own. [`YoloDetectorContractConfig`] is
//! the policy: a generation's detection table at a scale (a depth multiple,
//! a width multiple and a cap on a width), lowered to the dense model's
//! structure. Its backbone is the YOLO classifier's conv net ending in a
//! pooling aggregation; its fusion a top-down then a bottom-up
//! [`PyramidFusion`](crate::blocks::images::pyramid::PyramidFusion) of
//! cross-stage aggregations; its head a box and a class
//! [`PyramidTowerHead`](crate::blocks::images::heads::PyramidTowerHead) set.
//! The detection driver
//! ([`detection::driver`](crate::kits::images::detection::driver)) decodes
//! and selects its maps as its card says.
//!
//! The model's parameter paths are the dense model's own; [`interop`] maps
//! the release files' names onto them
//! ([`yolo_detector_rekey`](interop::ultralytics::yolo_detector_rekey)).
//!
//! The release files are AGPL-3.0; bunsen ships none of them.
//!
//! ## Architecture
#![doc = architecture_doc!("yolo/summary")]
//!
//! See [YOLO][mp:yolo] for the rest: the YOLO generations as one policy, the
//! scale rule, what YOLOv8, YOLO11 and YOLO26 each change, and the four tasks
//! over one body.
//!
//! [mp:dense_heads]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html
//! [mp:map_algebra]: https://zspacelabs.ai/bunsen/book/modelopedia/d-maps.html
//! [mp:pyramid_fusion]: https://zspacelabs.ai/bunsen/book/modelopedia/d-pyramid.html
//! [mp:yolo]: https://zspacelabs.ai/bunsen/book/modelopedia/f-yolo.html

pub mod pretrained;

pub mod interop;

mod contract;

pub use contract::*;

#[cfg(all(test, feature = "store"))]
mod toy_tests;
