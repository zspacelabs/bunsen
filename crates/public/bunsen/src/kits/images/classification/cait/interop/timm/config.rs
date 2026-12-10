//! The config conversion.

use crate::{
    errors::BunsenResult,
    kits::images::{
        classification::{
            cait::CaitContractConfig,
            vit::interop::timm::with_timm_config,
        },
        support::timm::interop::{
            TimmModelConfigMirror,
            timm_prefab,
        },
    },
};

/// The [`CaitContractConfig`] a timm `config.json` describes: the prefab of
/// its architecture's name (`cait_s24_224`, …), its `ViT` with the
/// config's classes, pool and size ([`with_timm_config`]).
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for an
/// architecture the kit has no prefab of; as [`with_timm_config`].
pub fn cait_contract_config(config: &TimmModelConfigMirror) -> BunsenResult<CaitContractConfig> {
    let contract: CaitContractConfig = timm_prefab(config, "cait")?;
    Ok(CaitContractConfig {
        vit: with_timm_config(contract.vit, config)?,
        ..contract
    })
}
