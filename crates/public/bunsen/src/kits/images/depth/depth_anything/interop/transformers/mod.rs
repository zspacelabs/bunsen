//! # Depth Anything in `transformers`' names
//!
//! A `transformers` `DepthAnythingForDepthEstimation` checkpoint (the Hub's
//! `depth-anything/Depth-Anything-V2-*-hf` repos) as the generic
//! [`DensePredictionModel`](crate::blocks::images::models::dense_prediction::DensePredictionModel):
//!
//! - **Config:** [`DepthAnythingConfigMirror`] and its `DINOv2` backbone
//!   section, [`Dinov2ConfigMirror`], under `transformers`' names and defaults;
//!   [`depth_anything_config`] of a parsed `config.json`, and
//!   [`depth_anything_config_from_str`] / [`depth_anything_config_from_path`].
//! - **Names:** [`depth_anything_rekey`], onto the dense model's paths, its
//!   backbone by [`dinov2_rekey`] onto the vision encoder's canonical names;
//!   `mask_token` and the coarsest fusion layer's never-run `residual_layer1`
//!   dropped.
//! - **Loading** (feature `store`): `load_depth_anything_tensors`, and
//!   `load_depth_anything`, a resource set's checkpoint into a model it builds.

#[cfg(feature = "store")]
mod weights;
#[cfg(feature = "store")]
pub use weights::*;

mod config;
mod rekey;

pub use config::*;
pub use rekey::*;

#[cfg(test)]
mod tests;
