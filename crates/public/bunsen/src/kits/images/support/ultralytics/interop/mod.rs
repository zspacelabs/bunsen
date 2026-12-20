//! # The Ultralytics release files
//!
//! - **Container** (feature `store`): [`read_ultralytics_tensors`], a release
//!   file's state dict, read from the pickle's `model` without the package that
//!   wrote it.
//! - **Class names** (feature `store`): [`read_ultralytics_class_names`], the
//!   names a release file's pickled model carries, in class order.
//! - **Names:** a checkpoint names each tensor by its layer's index in the
//!   model's layer table, `model.{layer}.{path}`. [`ultralytics_layers_rekey`]
//!   mounts each layer where a kit's model puts it, and drops the batch norms'
//!   counters; [`ultralytics_conv_rekey`] is a conv block's names (`conv`, and
//!   `bn` for its norm), and [`ultralytics_step_rekey`] a layer-table step's (a
//!   conv block, or an aggregation of any shape the YOLO kits build).
//!   [`ultralytics_dense_layers`] is a dense model's table below its head: the
//!   backbone's steps, then the fusion's.
//! - **Contract:** [`YOLO_DENSE_CONTRACT`], `yolo-dense`: the abstract
//!   build-catalog contract the YOLO dense predictors' contracts extend, the
//!   release file and the eval transform.

#[cfg(feature = "store")]
mod names;
#[cfg(feature = "store")]
mod weights;

#[cfg(feature = "store")]
pub use names::*;
#[cfg(feature = "store")]
pub use weights::*;

mod contract;
mod rekey;

pub use contract::*;
pub use rekey::*;

#[cfg(all(test, feature = "store"))]
mod tests;
