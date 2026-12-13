//! The config conversion.

use crate::{
    errors::BunsenResult,
    kits::images::{
        classification::resnetv2::ResNetV2ContractConfig,
        support::timm::interop::TimmModelConfigMirror,
    },
};

/// The [`ResNetV2ContractConfig`] a timm `config.json` describes: the
/// geometry of its architecture's class (`resnetv2_50x1_bit`, …), with its
/// class count and its global pool.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for an
/// architecture the kit has no architecture class of, or a pool the head
/// doesn't build (`''`).
pub fn resnetv2_contract_config(
    config: &TimmModelConfigMirror
) -> BunsenResult<ResNetV2ContractConfig> {
    let contract: ResNetV2ContractConfig =
        crate::kits::images::support::timm::interop::timm_architecture(
            config,
            "resnetv2-classifier",
        )?;
    with_resnetv2_timm_config(contract, config)
}

/// `contract`, an architecture's geometry, with a timm `config.json`'s
/// per-weights settings onto it: its classes and its pool. The architecture's
/// geometry is its template class's, in the catalog.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for a setting
/// the kit can't take.
pub fn with_resnetv2_timm_config(
    mut contract: ResNetV2ContractConfig,
    config: &TimmModelConfigMirror,
) -> BunsenResult<ResNetV2ContractConfig> {
    use crate::kits::images::support::timm::interop::timm_conv_global_pool;
    if let Some(pool) = timm_conv_global_pool(config, "resnetv2")? {
        contract.global_pool = pool;
    }
    contract.num_classes = config.num_classes;
    Ok(contract)
}
