//! # Object detection
//!
//! Image models that find objects: each detection a box in the source
//! image, a class and a score.
//!
//! - [`driver`]: what every detector shares, whatever its kit: images through a
//!   dense predictor's maps, decoded and selected as its card says, to
//!   [`Detection`](driver::Detection)s in source pixels.
//! - [`pretrained`]: the detection kits' table,
//!   [`detector_kit_factories`](pretrained::detector_kit_factories) (feature
//!   `store`).
//! - [`yolo`]: Ultralytics' YOLO detectors (`YOLOv8`), a preview.

pub mod driver;
pub mod pretrained;
pub mod yolo;
