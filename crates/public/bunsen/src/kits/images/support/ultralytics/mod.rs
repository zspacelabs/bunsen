//! # `ultralytics`: the Ultralytics ecosystem, for any image kit
//!
//! The image kits' shared tier for the checkpoints Ultralytics releases,
//! below each kit's own `interop::ultralytics`:
//!
//! - [`YoloGeneration`] and [`YoloScaleConfig`]: which layer tables a YOLO
//!   model is built from, and its size rule; and the blocks of those tables as
//!   map steps, for the YOLO kits (`layers`); and the dense models' shared
//!   body, the backbone and the fusion (`body`).
//! - [`interop`]: a release file's container (a pickle whose `model` is the
//!   pickled module, its tensors in float16), and the names its layer table
//!   gives each tensor (`model.{layer}.…`, a conv block's `conv` and `bn`).
//!
//! The checkpoints are AGPL-3.0, as the rows that name them say; bunsen
//! reads them where a user downloads them, and ships none.

mod body;
pub mod interop;
mod layers;

pub(crate) use body::*;
pub use layers::*;
