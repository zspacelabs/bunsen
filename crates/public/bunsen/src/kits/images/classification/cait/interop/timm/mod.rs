//! # `CaiT` as timm publishes it
//!
//! A timm hub repo's `CaiT` (`timm/cait_s24_224.fb_dist_in1k`):
//! its `config.json` names the architecture, which is one of the kit's
//! architecture classes, and its `model.safetensors` holds timm's `Cait` state
//! dict.
//!
//! - **Conversion:** [`cait_contract_config`], a timm `config.json` as the
//!   [`CaitContractConfig`](crate::kits::images::classification::cait::CaitContractConfig)
//!   it builds.
//! - **Names:** the vit kit's
//!   [`vit_row_splits`](crate::kits::images::classification::vit::interop::timm::vit_row_splits)
//!   (the fused `qkv`, split) and [`cait_rekey`], onto the model's canonical
//!   names.
//! - **Loading** (feature `store`): `load_cait_tensors`; with `cache`,
//!   `load_cait`, a resource set's checkpoint into a model it builds.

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
