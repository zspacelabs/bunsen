//! # The Ultralytics release files of YOLO depth estimators
//!
//! - **Names:** [`yolo_depth_estimator_rekey`], a release file's names (its
//!   layer table's indices) onto a
//!   [`DensePredictionModel`](crate::blocks::images::models::dense_prediction::DensePredictionModel)'
//!   s paths.
//! - **Loading** (feature `store`): `load_yolo_depth_estimator`, a resource
//!   set's checkpoint, over the shared `load_ultralytics`;
//!   `YoloDepthEstimatorContractConfig`'s `UltralyticsYoloContract` names its
//!   rekey, for it and for `load_ultralytics_tensors`, a release file's tensors
//!   into a model.

mod rekey;
#[cfg(feature = "store")]
mod weights;

pub use rekey::*;
#[cfg(feature = "store")]
pub use weights::*;
