//! # Pretrained `CaiT` models
//!
//! From a model's name to a loaded model, through the data layer's
//! pretrained machinery ([`data::pretrained`](crate::data::pretrained)).
//! The prefab map is always here: a geometry needs no features. The
//! providers, the hook and the factory need the `store` and `cache`
//! features, both default. Fetching a checkpoint needs `fetch`.
//!
//! The geometries are [`CaitContractConfig`](super::CaitContractConfig)'s
//! prefabs: 10 by timm's architecture names, each with 1000 classes at its
//! name's size. The checkpoints are the built-in catalog's builds of
//! [`CAIT_CATALOG_CONTRACT`] in its `timm` namespace, written by the catalog
//! builder's `timm-rows`: every timm hub repo of a prefab's architecture
//! (`timm/cait_s24_224.fb_dist_in1k`), each pinned at a
//! revision.
//!
//! Any timm hub repo of a prefab's architecture
//! (`hf:timm/cait_s24_224.fb_dist_in1k`) loads as its
//! `model.safetensors` and its `config.json`, whose architecture is the
//! prefab of its name, with the repo's classes, pool and size
//! ([`cait_contract_config`](super::interop::timm::cait_contract_config)).
//!
//! [`default_cait_factory`] is the index, and [`CaitConstructConfig`] its
//! hook: it builds the model, reads the checkpoint into it with
//! [`load_cait`](super::interop::timm::load_cait), and reads the build's
//! [`ImageModelCard`](crate::kits::images::support::card::ImageModelCard).
//! The loaded handle is an
//! [`ImageModelConstruct`](crate::kits::images::support::card::ImageModelConstruct)
//! of a
//! [`VisionEncoderModel`](crate::blocks::transformers::models::vision_encoder::VisionEncoderModel).

#[cfg(feature = "store")]
mod construct;
mod prefabs;
#[cfg(feature = "store")]
mod providers;

#[cfg(feature = "store")]
pub use construct::*;
#[cfg(feature = "store")]
pub use providers::*;
