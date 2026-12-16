//! The config conversion.

use alloc::format;

use crate::{
    blocks::transformers::models::vision_encoder::TokenPoolKind,
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::images::{
        classification::xcit::XCiTContractConfig,
        support::timm::interop::{
            TimmModelConfigMirror,
            timm_architecture,
        },
    },
};

/// The [`XCiTContractConfig`] a timm `config.json` describes: the geometry of
/// its architecture's class (`xcit_small_12_p16_224`, …), with the config's
/// classes (0 for a headless tower), its pool, and its input size.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for an
/// architecture the kit has no architecture class of, a pool other than the
/// class token's or the patch tokens' mean, or an input that isn't square or
/// has other channels than the architecture's.
pub fn xcit_contract_config(config: &TimmModelConfigMirror) -> BunsenResult<XCiTContractConfig> {
    let contract: XCiTContractConfig = timm_architecture(config, "xcit-classifier")?;
    try_with_xcit_timm_config(contract, config)
}

/// `contract`, an architecture's geometry, with a timm `config.json`'s
/// per-weights settings onto it: its classes, its pool and its input size. The
/// architecture's geometry is its template class's, in the catalog.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a setting
/// the kit can't take.
pub fn try_with_xcit_timm_config(
    mut contract: XCiTContractConfig,
    config: &TimmModelConfigMirror,
) -> BunsenResult<XCiTContractConfig> {
    let architecture = config.architecture.as_str();
    if let Some(pool) = config.global_pool.as_deref() {
        contract.global_pool = match TokenPoolKind::from_timm(pool) {
            Some(kind @ (TokenPoolKind::Token | TokenPoolKind::Avg)) => kind,
            _ => {
                return Err(BunsenError::unsupported(format!(
                    "timm's {architecture} with a {pool:?} pool: the xcit kit pools by token or \
                     avg"
                )));
            }
        };
    }
    let [channels, height, width] = config.pretrained_cfg.input_size;
    if height != width || channels != contract.in_channels {
        return Err(BunsenError::unsupported(format!(
            "timm's {architecture} at {channels}x{height}x{width}: the xcit kit takes square \
             images of {} channels",
            contract.in_channels
        )));
    }
    contract.image_size = height;
    contract.num_classes = config.num_classes;
    Ok(contract)
}
