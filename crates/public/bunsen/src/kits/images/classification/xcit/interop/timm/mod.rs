//! # `XCiT` as timm publishes it
//!
//! A timm hub repo's `XCiT` (`timm/xcit_small_12_p16_224.fb_in1k`): its
//! `config.json` names the architecture, which is one of the kit's architecture
//! classes, and its `model.safetensors` holds timm's `Xcit` state dict.
//!
//! - **Conversion:** [`xcit_contract_config`], a timm `config.json` as the
//!   [`XcitContractConfig`](crate::kits::images::classification::xcit::XcitContractConfig)
//!   it builds.
//! - **Names:** the vit kit's
//!   [`vit_row_splits`](crate::kits::images::classification::vit::interop::timm::vit_row_splits)
//!   (the layers' fused `qkv`, split) and [`xcit_rekey`], onto the model's
//!   names.
//! - **Loading** (feature `store`): `load_xcit_tensors`; with `cache`,
//!   `load_xcit`, a resource set's checkpoint into a model it builds.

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
