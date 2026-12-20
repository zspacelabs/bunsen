//! # The Ultralytics release files of YOLO detectors
//!
//! - **Names:** [`yolo_detector_rekey`], a release file's names (its layer
//!   table's indices) onto a
//!   [`DensePredictionModel`](crate::blocks::images::models::dense_prediction::DensePredictionModel)'
//!   s paths.
//! - **Loading** (feature `store`): `load_yolo_detector`, a resource set's
//!   checkpoint, over the shared `load_ultralytics`;
//!   `YoloDetectorContractConfig`'s `UltralyticsYoloContract` names its rekey,
//!   and its bin table checked, for it and for `load_ultralytics_tensors`, a
//!   release file's tensors into a model.

mod rekey;
#[cfg(feature = "store")]
mod weights;

pub use rekey::*;
#[cfg(feature = "store")]
pub use weights::*;
