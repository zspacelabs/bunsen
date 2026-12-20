//! # Depth estimation
//!
//! Image models that estimate each pixel's distance from the camera.
//!
//! - [`driver`]: what every depth model shares, whatever its kit: images
//!   through a dense predictor's depth map to a [`DepthMap`](driver::DepthMap)
//!   per source image, of the model's
//!   [`DepthKind`](crate::kits::images::support::card::DepthKind): metres, or a
//!   relative inverse depth (near large).
//! - [`pretrained`]: the depth kits' table,
//!   [`depth_kit_factories`](pretrained::depth_kit_factories) (feature
//!   `store`).
//! - [`depth_anything`]: Depth Anything V2's depth estimators, as
//!   `transformers` publishes them, a preview.
//! - [`yolo`]: Ultralytics' YOLO depth estimators (`YOLO26`'s), a preview.

pub mod depth_anything;
pub mod driver;
pub mod pretrained;
pub mod yolo;
