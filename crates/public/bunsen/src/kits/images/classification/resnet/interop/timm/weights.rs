//! Loading a timm `ResNet` checkpoint.

use burn::tensor::Device;

use crate::{
    blocks::images::models::conv_net::ConvNetModel,
    data::{
        formats::LoadPolicy,
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::{
        images::classification::resnet::{
            ResNetContractConfig,
            interop::torchvision::load_resnet_tensors,
            pretrained::CHECKPOINT,
        },
        support::interop::load_checkpoint_placed,
    },
};

/// The model of `loaded`'s timm safetensors checkpoint (its `checkpoint`),
/// built from `config`, under torchvision's names
/// ([`load_resnet_tensors`](super::super::torchvision::load_resnet_tensors)):
/// the file's precision, or wider as `policy` asks.
///
/// # Errors
/// As [`SafetensorsCheckpoint::tensors`](crate::data::formats::SafetensorsCheckpoint::tensors)
/// reading the file; otherwise as `load_resnet_tensors`, under a frame naming
/// the file, and [`LoadPolicy::place`](crate::data::formats::LoadPolicy::place).
#[cfg(feature = "cache")]
pub fn load_resnet(
    loaded: &LoadedResourceSet,
    config: &ResNetContractConfig,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<ConvNetModel> {
    load_checkpoint_placed(
        loaded,
        CHECKPOINT,
        config,
        device,
        policy,
        load_resnet_tensors,
    )
}
