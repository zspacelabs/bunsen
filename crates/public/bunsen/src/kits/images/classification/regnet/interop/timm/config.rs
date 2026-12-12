//! The config conversion.

use crate::{
    errors::BunsenResult,
    kits::images::{
        classification::regnet::RegNetContractConfig,
        support::timm::interop::TimmModelConfigMirror,
    },
};

/// The [`RegNetContractConfig`] a timm `config.json` describes: the geometry of
/// its architecture's class (`regnety_032`, …), with its class count (0
/// for a headless trunk) and its global pool.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for an
/// architecture the kit has no architecture class of, or a pool the head
/// doesn't build (`''`).
pub fn regnet_contract_config(
    config: &TimmModelConfigMirror
) -> BunsenResult<RegNetContractConfig> {
    let contract: RegNetContractConfig =
        crate::kits::images::support::timm::interop::timm_architecture(
            config,
            "regnet-classifier",
        )?;
    with_regnet_timm_config(contract, config)
}

/// `contract`, an architecture's geometry, with a timm `config.json`'s
/// per-weights settings onto it: its classes and its pool. The architecture's
/// geometry is its template class's, in the catalog.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for a setting
/// the kit can't take.
pub fn with_regnet_timm_config(
    mut contract: RegNetContractConfig,
    config: &TimmModelConfigMirror,
) -> BunsenResult<RegNetContractConfig> {
    use crate::kits::images::support::timm::interop::timm_conv_global_pool;
    if let Some(pool) = timm_conv_global_pool(config, "regnet")? {
        contract.global_pool = pool;
    }
    contract.num_classes = config.num_classes;
    Ok(contract)
}
