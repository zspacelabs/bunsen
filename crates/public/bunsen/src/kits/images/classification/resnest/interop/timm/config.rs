//! The config conversion.

use crate::{
    errors::BunsenResult,
    kits::images::{
        classification::resnest::ResNeStContractConfig,
        support::timm::interop::TimmModelConfigMirror,
    },
};

/// The [`ResNeStContractConfig`] a timm `config.json` describes: the geometry
/// of its architecture's class (`resnest50d`, …), with its class count
/// and its global pool.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for an
/// architecture the kit has no architecture class of, a headless model (0
/// classes), or a pool the head doesn't build (`''`).
pub fn resnest_contract_config(
    config: &TimmModelConfigMirror
) -> BunsenResult<ResNeStContractConfig> {
    let contract: ResNeStContractConfig =
        crate::kits::images::support::timm::interop::timm_architecture(
            config,
            "resnest-classifier",
        )?;
    with_resnest_timm_config(contract, config)
}

/// `contract`, an architecture's geometry, with a timm `config.json`'s
/// per-weights settings onto it: its classes and its pool. The architecture's
/// geometry is its template class's, in the catalog.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for a setting
/// the kit can't take.
pub fn with_resnest_timm_config(
    mut contract: ResNeStContractConfig,
    config: &TimmModelConfigMirror,
) -> BunsenResult<ResNeStContractConfig> {
    use crate::kits::images::support::timm::interop::timm_conv_global_pool;
    if let Some(pool) = timm_conv_global_pool(config, "resnest")? {
        contract.resnet.global_pool = pool;
    }
    contract.resnet.num_classes = config.num_classes;
    Ok(contract)
}
