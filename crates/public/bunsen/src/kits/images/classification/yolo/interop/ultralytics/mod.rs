//! # YOLO classifiers as Ultralytics releases them
//!
//! A release file (`yolov8n-cls.pt`) is a pickle whose `model` is the
//! pickled classification model, in float16
//! ([`read_ultralytics_tensors`](crate::kits::images::support::ultralytics::interop::read_ultralytics_tensors)).
//! Its tensors are named by the model's layer table, `model.{layer}.…`.
//!
//! - **Names:** [`yolo_classifier_rekey`], onto the conv net's paths.
//! - **Loading** (feature `store`): `load_yolo_classifier`, a resource set's
//!   checkpoint, over the shared `load_ultralytics`;
//!   `YoloClassifierContractConfig`'s `UltralyticsYoloContract` names its
//!   rekey, for it and for `load_ultralytics_tensors`, a release file's tensors
//!   into a model.

#[cfg(feature = "store")]
mod weights;

#[cfg(feature = "store")]
pub use weights::*;

mod rekey;

pub use rekey::*;

#[cfg(test)]
mod tests;
