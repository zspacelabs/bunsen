//! Loading a timm `DeiT` checkpoint.

use crate::{
    blocks::transformers::models::vision_encoder::VisionEncoderModel,
    errors::BunsenResult,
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
    loaded: &crate::data::resources::LoadedResourceSet,
    config: &crate::kits::images::classification::deit::DeiTContractConfig,
    device: &burn::tensor::Device,
    policy: crate::data::formats::LoadPolicy,
) -> BunsenResult<VisionEncoderModel> {
    crate::kits::support::interop::load_checkpoint_placed(
        loaded,
        crate::kits::images::classification::deit::pretrained::CHECKPOINT,
        config,
        device,
        policy,
        crate::kits::images::classification::vit::interop::timm::load_vit_tensors,
    )
}
