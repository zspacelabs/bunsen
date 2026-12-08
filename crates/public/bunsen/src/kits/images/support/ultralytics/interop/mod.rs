//! # The Ultralytics release files
//!
//! - **Container** (feature `store`): [`read_ultralytics_tensors`], a release
//!   file's state dict, read from the pickle's `model` without the package that
//!   wrote it; with `cache`, `load_ultralytics_placed`, a resource set's
//!   checkpoint into a model.
//! - **Names:** a checkpoint names each tensor by its layer's index in the
//!   model's layer table, `model.{layer}.{path}`. [`ultralytics_layers_rekey`]
//!   mounts each layer where a kit's model puts it, and drops the batch norms'
//!   counters; [`ultralytics_conv_rekey`] is a conv block's names (`conv`, and
//!   `bn` for its norm).

#[cfg(feature = "store")]
mod weights;

#[cfg(feature = "store")]
pub use weights::*;

mod rekey;

pub use rekey::*;

#[cfg(all(test, feature = "store"))]
mod tests;
