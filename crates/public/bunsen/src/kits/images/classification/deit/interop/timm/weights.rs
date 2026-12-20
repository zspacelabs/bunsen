//! Loading a timm `DeiT` checkpoint.

use burn::tensor::Device;

use crate::{
    blocks::transformers::models::vision_encoder::VisionEncoderModel,
    data::{
        formats::LoadPolicy,
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::{
        images::classification::{
            deit::{
                DeiTContractConfig,
                pretrained::CHECKPOINT,
            },
            vit::interop::timm::load_vit_tensors,
        },
        support::interop::load_checkpoint_placed,
    },
};

/// The model of `loaded`'s timm checkpoint (its `checkpoint`), built from
/// `config`: the file's precision, or wider as `policy` asks; the generic
/// [`load_checkpoint_placed`](crate::kits::support::interop::load_checkpoint_placed)
/// over the vit kit's
/// [`load_vit_tensors`](crate::kits::images::classification::vit::interop::timm::load_vit_tensors).
///
/// # Errors
/// As
/// [`load_checkpoint_placed`](crate::kits::support::interop::load_checkpoint_placed):
/// reading the file, building `config`'s model, `load_vit_tensors` under a
/// frame naming the file, and the policy's placement.
#[cfg(feature = "cache")]
pub fn load_deit(
    loaded: &LoadedResourceSet,
    config: &DeiTContractConfig,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<VisionEncoderModel> {
    load_checkpoint_placed(loaded, CHECKPOINT, config, device, policy, load_vit_tensors)
}
