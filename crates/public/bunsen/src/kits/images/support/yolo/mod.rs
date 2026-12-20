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

mod body;
mod layers;

pub(crate) use body::*;
pub use layers::*;
