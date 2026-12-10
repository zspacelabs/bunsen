//! The config conversion.

use crate::{
    errors::BunsenResult,
    kits::images::{
        classification::{
            beit::BeitContractConfig,
            vit::interop::timm::with_timm_config,
        },
        support::timm::interop::{
            TimmModelConfigMirror,
            timm_prefab,
        },
    },
};

/// The [`BeitContractConfig`] a timm `config.json` describes: the prefab of
/// its architecture's name (`beit_base_patch16_224`, …), its `ViT` with the
/// config's classes, pool and size ([`with_timm_config`]).
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for an
/// architecture the kit has no prefab of; as [`with_timm_config`].
pub fn beit_contract_config(config: &TimmModelConfigMirror) -> BunsenResult<BeitContractConfig> {
    let contract: BeitContractConfig = timm_prefab(config, "beit")?;
    Ok(BeitContractConfig {
        vit: with_timm_config(contract.vit, config)?,
        ..contract
    })
}
