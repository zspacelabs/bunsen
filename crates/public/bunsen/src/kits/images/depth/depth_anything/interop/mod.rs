//! # Checkpoint names and configs the Depth Anything kit reads
//!
//! - [`transformers`]: the `transformers` checkpoints (the `-hf` repos'
//!   `DepthAnythingForDepthEstimation`), their `config.json` and state-dict
//!   names.
//! - [`video_depth_anything`]: upstream Video Depth Anything's checkpoints
//!   (`.pth` state dicts of its `VideoDepthAnything`) and their names.

pub mod transformers;
pub mod video_depth_anything;
