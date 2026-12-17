//! The config conversion.

use crate::{
    errors::BunsenResult,
    kits::images::{
        classification::{
            cait::CaiTContractConfig,
            vit::interop::timm::try_with_timm_config,
        },
        support::timm::interop::{
            TimmModelConfigMirror,
            timm_architecture,
        },
    },
};

/// The [`CaiTContractConfig`] a timm `config.json` describes: the geometry of
/// its architecture's class (`cait_s24_224`, …), its `ViT` with the
/// config's classes, pool and size ([`try_with_timm_config`]).
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for an
/// architecture the kit has no architecture class of; as
/// [`try_with_timm_config`].
pub fn cait_contract_config(config: &TimmModelConfigMirror) -> BunsenResult<CaiTContractConfig> {
    let contract: CaiTContractConfig = timm_architecture(config, "cait-classifier")?;
    try_with_cait_timm_config(contract, config)
}

/// `contract`, an architecture's geometry, with a timm `config.json`'s
/// per-weights settings onto it: its `ViT` tower's classes, pool and input
/// size. The architecture's geometry is its template class's, in the catalog.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a setting
/// the kit can't take.
pub fn try_with_cait_timm_config(
    contract: CaiTContractConfig,
    config: &TimmModelConfigMirror,
) -> BunsenResult<CaiTContractConfig> {
    Ok(CaiTContractConfig {
        vit: try_with_timm_config(contract.vit, config)?,
        ..contract
    })
}
