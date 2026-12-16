//! The config conversion.

use crate::{
    errors::BunsenResult,
    kits::images::{
        classification::{
            deit::DeiTContractConfig,
            vit::interop::timm::try_with_timm_config,
        },
        support::timm::interop::{
            TimmModelConfigMirror,
            timm_architecture,
        },
    },
};

/// The [`DeiTContractConfig`] a timm `config.json` describes: the geometry of
/// its architecture's class (`deit_base_patch16_224`, …), its `ViT` with the
/// config's classes, pool and size
/// ([`try_with_timm_config`]).
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for an
/// architecture the kit has no architecture class of; as
/// [`try_with_timm_config`].
pub fn deit_contract_config(config: &TimmModelConfigMirror) -> BunsenResult<DeiTContractConfig> {
    let contract: DeiTContractConfig = timm_architecture(config, "deit-classifier")?;
    try_with_deit_timm_config(contract, config)
}

/// `contract`, an architecture's geometry, with a timm `config.json`'s
/// per-weights settings onto it: its `ViT` tower's classes, pool and input
/// size. The architecture's geometry is its template class's, in the catalog.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a setting
/// the kit can't take.
pub fn try_with_deit_timm_config(
    contract: DeiTContractConfig,
    config: &TimmModelConfigMirror,
) -> BunsenResult<DeiTContractConfig> {
    Ok(DeiTContractConfig {
        vit: try_with_timm_config(contract.vit, config)?,
        ..contract
    })
}
