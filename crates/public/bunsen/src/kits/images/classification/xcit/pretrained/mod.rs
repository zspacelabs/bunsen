//! # Pretrained `XCiT` models
//!
//! From a model's name to a loaded model, through the data layer's
//! pretrained machinery ([`data::pretrained`](crate::data::pretrained)).
//! The prefab map is always here: a geometry needs no features. The
//! providers, the hook and the factory need the `store` and `cache`
//! features, both default. Fetching a checkpoint needs `fetch`.
//!
//! The geometries are [`XcitContractConfig`](super::XcitContractConfig)'s
//! prefabs: 28 by timm's architecture names, each with 1000 classes at its
//! name's size. The checkpoints are the built-in catalog's builds of
//! [`XCIT_CATALOG_CONTRACT`] in its `timm` namespace, written by the catalog
//! builder's `timm-rows`: every timm hub repo of a prefab's architecture
//! (`timm/xcit_small_12_p16_224.fb_in1k`), each pinned at a
//! revision.
//!
//! Any timm hub repo of a prefab's architecture
//! (`hf:timm/xcit_small_12_p16_224.fb_in1k`) loads as its
//! `model.safetensors` and its `config.json`, whose architecture is the
//! prefab of its name, with the repo's classes, pool and size
//! ([`xcit_contract_config`](super::interop::timm::xcit_contract_config)).
//!
//! [`default_xcit_factory`] is the index, and [`XcitConstructConfig`] its
//! hook: it builds the model, reads the checkpoint into it with
//! [`load_xcit`](super::interop::timm::load_xcit), and reads the build's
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
