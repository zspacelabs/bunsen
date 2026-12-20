//! The config conversion.

use crate::{
    errors::BunsenResult,
    kits::images::{
        classification::res2net::Res2NetContractConfig,
        support::timm::interop::{
            TimmModelConfigMirror,
            timm_architecture,
        },
    },
};

/// The [`Res2NetContractConfig`] a timm `config.json` describes: the geometry
/// of its architecture's class (`res2net50_26w_4s`, …), with its class count
/// and its global pool.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for an
/// architecture the kit has no architecture class of, a headless model (0
/// classes), or a pool the head doesn't build (`''`).
pub fn res2net_contract_config(
    config: &TimmModelConfigMirror
) -> BunsenResult<Res2NetContractConfig> {
    let contract: Res2NetContractConfig = timm_architecture(config, "res2net-classifier")?;
    try_with_res2net_timm_config(contract, config)
}

/// `contract`, an architecture's geometry, with a timm `config.json`'s
/// per-weights settings onto it: its classes and its pool. The architecture's
/// geometry is its template class's, in the catalog.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a setting
/// the kit can't take.
pub fn try_with_res2net_timm_config(
    mut contract: Res2NetContractConfig,
    config: &TimmModelConfigMirror,
) -> BunsenResult<Res2NetContractConfig> {
    use crate::kits::images::support::timm::interop::timm_conv_global_pool;
    if let Some(pool) = timm_conv_global_pool(config, "res2net")? {
        contract.resnet.global_pool = pool;
    }
    contract.resnet.num_classes = config.num_classes;
    Ok(contract)
}
