//! # Pretrained `XCiT` models
//!
//! From a model's name to a loaded model, through the data layer's
//! pretrained machinery ([`data::pretrained`](crate::data::pretrained)).
//! The
//! providers, the hook and the factory need the `store` and `cache`
//! features, both default. Fetching a checkpoint needs `fetch`.
//!
//! The geometries are the built-in catalog's architecture classes, each a
//! [`XcitContractConfig`](super::XcitContractConfig): 28 by timm's architecture names, each with 1000
//! classes at its name's size. The checkpoints are the built-in catalog's
//! builds of [`XCIT_CATALOG_CONTRACT`] in its `timm` namespace, written by the
//! catalog builder's `timm-rows`: every timm hub repo of an architecture the
//! kit has a class of (`timm/xcit_small_12_p16_224.fb_in1k`), each pinned at a
//! revision.
//!
//! Any timm hub repo of an architecture the kit has a class of
//! (`hf:timm/xcit_small_12_p16_224.fb_in1k`) loads as its
//! `model.safetensors` and its `config.json`, whose architecture names its
//! class, whose geometry it takes, with the repo's classes, pool and size ([`xcit_contract_config`](super::interop::timm::xcit_contract_config)).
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
#[cfg(feature = "store")]
mod providers;

#[cfg(feature = "store")]
pub use construct::*;
#[cfg(feature = "store")]
pub use providers::*;
