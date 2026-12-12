//! # Pretrained Swin V1 models
//!
//! From a model's name to a loaded model, through the data layer's
//! pretrained machinery ([`data::pretrained`](crate::data::pretrained)).
//! The
//! providers, the hook and the factory need the `store` and `cache`
//! features, both default. Fetching a checkpoint needs `fetch`.
//!
//! The geometries are the built-in catalog's architecture classes, each a
//! [`SwinV1ContractConfig`](super::SwinV1ContractConfig): 9 by timm's architecture names, each with 1000 classes
//! at its name's size. The checkpoints are the built-in catalog's builds of
//! [`SWIN_V1_CATALOG_CONTRACT`] in its `timm` namespace, written by the
//! catalog builder's `timm-rows`: every timm hub repo of an architecture the
//! kit has a class of (`timm/swin_tiny_patch4_window7_224.ms_in1k`), each
//! pinned at a revision: 19, the `ImageNet`-1k ones binding its labels, and the
//! six `ImageNet`-22k pretrainings (`swin_base_patch4_window7_224.ms_in22k`)
//! none, their 21841 classes no label set of the catalog's.
//!
//! Any timm hub repo of an architecture the kit has a class of
//! (`hf:timm/swin_tiny_patch4_window7_224.ms_in1k`) loads as its
//! `model.safetensors` and its `config.json`, whose architecture names its
//! class, whose geometry it takes, with the repo's classes, pool and size ([`swin_v1_contract_config`](super::interop::timm::swin_v1_contract_config)).
//!
//! [`default_swin_v1_factory`] is the index, and [`SwinV1ConstructConfig`]
//! its hook: it builds the model, reads the checkpoint into it with
//! [`load_swin`](super::super::interop::timm::load_swin), and reads the
//! build's [`ImageModelCard`](crate::kits::images::support::card::ImageModelCard).
//! The loaded handle is an
//! [`ImageModelConstruct`](crate::kits::images::support::card::ImageModelConstruct)
//! of a
//! [`StagedVisionEncoderModel`](crate::blocks::transformers::models::staged_vision_encoder::StagedVisionEncoderModel).

#[cfg(feature = "store")]
mod construct;
#[cfg(feature = "store")]
mod providers;

#[cfg(feature = "store")]
pub use construct::*;
#[cfg(feature = "store")]
pub use providers::*;
