//! # YOLO classifiers
//!
//! The image classifiers of Ultralytics' YOLO releases, with the checkpoints
//! they publish: `YOLOv8`'s classifiers (`yolov8n-cls` to `yolov8x-cls`),
//! `YOLO11`'s (`yolo11n-cls` to `yolo11x-cls`) and `YOLO26`'s
//! (`yolo26n-cls` to `yolo26x-cls`, on `YOLO11`'s graph), trained on
//! `ImageNet`-1k. The
//! kit is a preview: its policy and its names may change until its rows are
//! validated.
//!
//! [`pretrained`] names the released builds, by the release files' names;
//! each states its [`YoloClassifierContractConfig`].
//!
//! # The model
//!
//! A YOLO classifier is the generic conv net,
//! [`ConvNetModel`](crate::blocks::images::models::conv_net::ConvNetModel):
//! the kit has no model type of its own. [`YoloClassifierContractConfig`] is
//! the policy: a generation's layer table at a scale (a depth multiple, a
//! width multiple and a cap on a width), lowered to the conv net's
//! structure. Each stage is a strided conv block and a cross-stage
//! aggregation ([`MapAggregate2d`](crate::blocks::maps::MapAggregate2d)) of
//! residual pairs or, in `YOLO11` and `YOLO26`, nested aggregations, whose
//! last stage ends in an aggregation of attention layers, each a residual of
//! a [`SpatialSelfAttention`](crate::blocks::images::attention::SpatialSelfAttention)
//! and one of a feed-forward.
//!
//! The model's parameter paths are the conv net's own; [`interop`] maps the
//! release files' names onto them
//! ([`yolo_classifier_rekey`](interop::ultralytics::yolo_classifier_rekey)).
//!
//! The release files are AGPL-3.0; bunsen ships none of them.

pub mod pretrained;

pub mod interop;

mod contract;

pub use contract::*;

#[cfg(all(test, feature = "store"))]
mod toy_tests;
