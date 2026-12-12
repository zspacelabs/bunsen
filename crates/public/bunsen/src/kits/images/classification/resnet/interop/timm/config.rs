//! The config conversion.

use crate::{
    errors::BunsenResult,
    kits::images::{
        classification::resnet::ResNetContractConfig,
        support::timm::interop::TimmModelConfigMirror,
    },
};

/// The [`ResNetContractConfig`] a timm `config.json` describes: the geometry of
/// its architecture's class (`resnet50`, `resnet50_gn`, …), with its class
/// count and its global pool.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for an
/// architecture the kit has no architecture class of (`resnest50d`, …), a
/// headless model (0 classes), or a pool timm's `SelectAdaptivePool2d` names
/// but the head doesn't build (`''`, no pool).
pub fn resnet_contract_config(
    config: &TimmModelConfigMirror
) -> BunsenResult<ResNetContractConfig> {
    let contract: ResNetContractConfig =
        crate::kits::images::support::timm::interop::timm_architecture(
            config,
            "resnet-classifier",
        )?;
    with_resnet_timm_config(contract, config)
}

/// `contract`, an architecture's geometry, with a timm `config.json`'s
/// per-weights settings onto it: its classes and its pool. The architecture's
/// geometry is its template class's, in the catalog.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for a setting
/// the kit can't take.
pub fn with_resnet_timm_config(
    mut contract: ResNetContractConfig,
    config: &TimmModelConfigMirror,
) -> BunsenResult<ResNetContractConfig> {
    use crate::kits::images::support::timm::interop::timm_conv_global_pool;
    if let Some(pool) = timm_conv_global_pool(config, "resnet")? {
        contract.global_pool = pool;
    }
    contract.num_classes = config.num_classes;
    Ok(contract)
}
