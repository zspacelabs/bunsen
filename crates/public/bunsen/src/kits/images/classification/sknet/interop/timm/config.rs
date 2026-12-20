//! The config conversion.

use crate::{
    errors::BunsenResult,
    kits::images::{
        classification::sknet::SKNetContractConfig,
        support::timm::interop::{
            TimmModelConfigMirror,
            timm_architecture,
        },
    },
};

/// The [`SKNetContractConfig`] a timm `config.json` describes: the geometry of
/// its architecture's class (`skresnet18`, …), with its class count
/// and its global pool.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for an
/// architecture the kit has no architecture class of, a headless model (0
/// classes), or a pool the head doesn't build (`''`).
pub fn sknet_contract_config(config: &TimmModelConfigMirror) -> BunsenResult<SKNetContractConfig> {
    let contract: SKNetContractConfig = timm_architecture(config, "sknet-classifier")?;
    try_with_sknet_timm_config(contract, config)
}

/// `contract`, an architecture's geometry, with a timm `config.json`'s
/// per-weights settings onto it: its classes and its pool. The architecture's
/// geometry is its template class's, in the catalog.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a setting
/// the kit can't take.
pub fn try_with_sknet_timm_config(
    mut contract: SKNetContractConfig,
    config: &TimmModelConfigMirror,
) -> BunsenResult<SKNetContractConfig> {
    use crate::kits::images::support::timm::interop::timm_conv_global_pool;
    if let Some(pool) = timm_conv_global_pool(config, "sknet")? {
        contract.resnet.global_pool = pool;
    }
    contract.resnet.num_classes = config.num_classes;
    Ok(contract)
}
