//! Loading a timm `Res2Net` checkpoint.

use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::Device,
};

use super::res2net_rekey;
use crate::{
    blocks::images::models::conv_net::ConvNetModel,
    burner::module::CanonicalKeys,
    data::{
        formats::{
            LoadPolicy,
            NamedTensorsApplied,
        },
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::{
        images::classification::{
            res2net::{
                Res2NetContractConfig,
                pretrained::CHECKPOINT,
            },
            resnet::interop::torchvision::ResNetStateLayout,
        },
        support::interop::load_checkpoint_placed,
    },
};

/// Loads tensors named as timm's `Res2Net` state dict into `model`:
/// [`Rekey::apply_to`](crate::burner::module::Rekey::apply_to) under
/// [`res2net_rekey`] of the model's layout ([`ResNetStateLayout::of`]), then
/// the model's [canonical names](crate::burner::module::CanonicalKeys).
///
/// # Errors
/// As [`Rekey::apply_to`](crate::burner::module::Rekey::apply_to), when the
/// checkpoint does not load into the model.
pub fn load_res2net_tensors(
    model: &mut ConvNetModel,
    tensors: impl IntoIterator<Item = PackTensor>,
) -> BunsenResult<NamedTensorsApplied> {
    res2net_rekey(ResNetStateLayout::of(model))
        .then(model.canonical_rekey())
        .apply_to(model, tensors)
}

/// The model of `loaded`'s timm safetensors checkpoint (its `checkpoint`),
/// built from `config`: the file's precision, or wider as `policy` asks.
///
/// # Errors
/// As [`SafetensorsCheckpoint::tensors`](crate::data::formats::SafetensorsCheckpoint::tensors)
/// reading the file; otherwise as [`load_res2net_tensors`], under a frame
/// naming the file, and
/// [`LoadPolicy::place`](crate::data::formats::LoadPolicy::place).
#[cfg(feature = "cache")]
pub fn load_res2net(
    loaded: &LoadedResourceSet,
    config: &Res2NetContractConfig,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<ConvNetModel> {
    load_checkpoint_placed(
        loaded,
        CHECKPOINT,
        config,
        device,
        policy,
        load_res2net_tensors,
    )
}
