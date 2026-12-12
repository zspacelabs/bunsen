//! The config conversion.

use crate::{
    errors::BunsenResult,
    kits::images::{
        classification::swin::{
            interop::timm::swin_timm_input,
            v2::SwinV2ContractConfig,
        },
        support::timm::interop::TimmModelConfigMirror,
    },
};

/// The [`SwinV2ContractConfig`] a timm `config.json` describes: the geometry of
/// its architecture's class (`swinv2_tiny_window8_256`, …), with its class
/// count, its pool and its input size.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for an
/// architecture the kit has no architecture class of, a pool the head doesn't
/// build, or an input that isn't square or has other channels than the
/// architecture's.
pub fn swin_v2_contract_config(
    config: &TimmModelConfigMirror
) -> BunsenResult<SwinV2ContractConfig> {
    let contract: SwinV2ContractConfig =
        crate::kits::images::support::timm::interop::timm_architecture(
            config,
            "swin-v2-classifier",
        )?;
    with_swin_v2_timm_config(contract, config)
}

/// `contract`, an architecture's geometry, with a timm `config.json`'s
/// per-weights settings onto it: its classes, its pool and its input size. The
/// architecture's geometry is its template class's, in the catalog.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for a setting
/// the kit can't take.
pub fn with_swin_v2_timm_config(
    mut contract: SwinV2ContractConfig,
    config: &TimmModelConfigMirror,
) -> BunsenResult<SwinV2ContractConfig> {
    let (image_size, pool) = swin_timm_input(config, "swin v2", contract.in_channels)?;
    contract.image_size = image_size;
    if let Some(pool) = pool {
        contract.global_pool = pool;
    }
    contract.num_classes = config.num_classes;
    Ok(contract)
}
