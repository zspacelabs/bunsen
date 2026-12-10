//! # Semantic segmentation
//!
//! Image models that label every pixel: each a class of the model's.
//!
//! - [`driver`]: what every semantic segmenter shares, whatever its kit: images
//!   through a dense predictor's class-logit map to a
//!   [`ClassMap`](driver::ClassMap) per source image.
//! - [`yolo`]: Ultralytics' YOLO semantic segmenters (`YOLO26`'s), a preview.

pub mod driver;
pub mod yolo;
