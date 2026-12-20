//! # `yolo`: the YOLO model structure, for the YOLO kits
//!
//! What the YOLO kits build their models from, whatever reads their
//! checkpoints:
//!
//! - [`YoloGeneration`] and [`YoloScaleConfig`]: which layer tables a YOLO
//!   model is built from, and its size rule; and the blocks of those tables as
//!   map steps (`layers`).
//! - The dense models' shared body, the backbone and the fusion over its taps
//!   (`body`).
//!
//! The release files these models load are the Ultralytics format's, in
//! [`ultralytics`](super::ultralytics).
//!
//! ## Architecture
#![doc = architecture_doc!("yolo/summary")]
//!
#![doc = architecture_doc!("yolo/lineage")]
//!
#![doc = architecture_doc!("yolo/scale")]
//!
#![doc = architecture_doc!("yolo/v8")]
//!
#![doc = architecture_doc!("yolo/v11")]
//!
#![doc = architecture_doc!("yolo/v26")]
//!
#![doc = architecture_doc!("yolo/tasks")]
//!
#![doc = architecture_doc!("yolo/releases")]
//!
//! [mp:class_maps]: https://zspacelabs.ai/bunsen/book/modelopedia/d-classmaps.html
//! [mp:dense_heads]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html
//! [mp:dense_heads/decode]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html#decode
//! [mp:dense_heads/distances]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html#distances
//! [mp:dense_heads/one_to_one]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html#one_to_one
//! [mp:dense_heads/towers]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html#towers
//! [mp:depth_outputs]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html
//! [mp:map_algebra]: https://zspacelabs.ai/bunsen/book/modelopedia/d-maps.html
//! [mp:map_algebra/aggregation]: https://zspacelabs.ai/bunsen/book/modelopedia/d-maps.html#aggregation
//! [mp:mask_prototypes]: https://zspacelabs.ai/bunsen/book/modelopedia/d-masks.html
//! [mp:pyramid_fusion]: https://zspacelabs.ai/bunsen/book/modelopedia/d-pyramid.html
//! [ref:jocher2026yolo26]: https://arxiv.org/abs/2606.03748
//! [ref:redmon2016yolo]: https://arxiv.org/abs/1506.02640
//! [ref:ultralytics2023yolov8]: https://docs.ultralytics.com/models/yolov8/
//! [ref:ultralytics2024yolo11]: https://docs.ultralytics.com/models/yolo11/
//! [ref:wang2024yolov10]: https://arxiv.org/abs/2405.14458
#![doc = embed_doc_image::embed_image!("fig:yolo_tasks", "doc/architecture/fig/yolo_tasks.svg")]

mod body;
mod layers;

pub(crate) use body::*;
pub use layers::*;
