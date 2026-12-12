//! # `BEiT` as timm publishes it
//!
//! A timm hub repo's `BEiT` (`timm/beit_base_patch16_224.in22k_ft_in22k_in1k`):
//! its `config.json` names the architecture, which is one of the kit's
//! architecture classes, and its `model.safetensors` holds timm's `Beit` state
//! dict.
//!
//! - **Conversion:** [`beit_contract_config`], a timm `config.json` as the
//!   [`BeitContractConfig`](crate::kits::images::classification::beit::BeitContractConfig)
//!   it builds.
//! - **Names:** the vit kit's
//!   [`vit_row_splits`](crate::kits::images::classification::vit::interop::timm::vit_row_splits)
//!   (the fused `qkv`, split) and [`beit_rekey`], onto the model's canonical
//!   names.
//! - **Loading** (feature `store`): `load_beit_tensors`; with `cache`,
//!   `load_beit`, a resource set's checkpoint into a model it builds.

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
