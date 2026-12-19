//! # Pretrained Depth Anything models
//!
//! From a model's name to a loaded model, through the data layer's build
//! machinery ([`data::builds`](crate::data::builds)). The providers, the hook
//! and the factory need the `store` and `cache` features, both default.
//! Fetching a checkpoint needs `fetch`.
//!
//! The checkpoints are the built-in catalog's builds of
//! [`DEPTH_ANYTHING_CATALOG_CONTRACT`]: each a `transformers` checkpoint and
//! the `config.json` its geometry is read from
//! ([`depth_anything_config_from_path`](super::interop::transformers::depth_anything_config_from_path)),
//! stating its eval transform.
//!
//! [`default_depth_anything_factory`] is the index, and
//! [`DepthAnythingConstructConfig`] its hook: it builds the model, reads the
//! checkpoint into it with
//! [`load_depth_anything`](super::interop::transformers::load_depth_anything),
//! and reads the build's
//! [`ImageModelCard`](crate::kits::images::support::card::ImageModelCard),
//! with its depth data. The loaded handle is an
//! [`ImageModelConstruct`](crate::kits::images::support::card::ImageModelConstruct)
//! of a
//! [`DensePredictionModel`](crate::blocks::images::models::dense_prediction::DensePredictionModel).

#[cfg(feature = "store")]
mod construct;
#[cfg(feature = "store")]
mod providers;

#[cfg(feature = "store")]
pub use construct::*;
#[cfg(feature = "store")]
pub use providers::*;
