//! Loading a timm `XCiT` checkpoint.

use burn::store::burn_pack::Tensor as PackTensor;

use super::xcit_rekey;
use crate::{
    blocks::transformers::models::vision_encoder::VisionEncoderModel,
    data::formats::NamedTensorsApplied,
    errors::BunsenResult,
    kits::images::classification::vit::interop::timm::load_vit_kin_tensors,
};

/// Loads tensors named as timm's `Xcit` state dict into `model`: the vit
/// kit's [`load_vit_kin_tensors`] under [`xcit_rekey`].
///
/// # Errors
/// As [`load_vit_kin_tensors`]: splitting the fused projections, or the
/// checkpoint not loading into the model.
pub fn load_xcit_tensors(
    model: &mut VisionEncoderModel,
    tensors: impl IntoIterator<Item = PackTensor>,
) -> BunsenResult<NamedTensorsApplied> {
    load_vit_kin_tensors(model, tensors, xcit_rekey())
}

/// The model of `loaded`'s timm checkpoint (its `checkpoint`), built from
/// `config`: the file's precision, or wider as `policy` asks; the generic
/// [`load_checkpoint_placed`](crate::kits::support::interop::load_checkpoint_placed)
/// over [`load_xcit_tensors`].
///
/// # Errors
/// As
/// [`load_checkpoint_placed`](crate::kits::support::interop::load_checkpoint_placed):
/// reading the file, building `config`'s model, [`load_xcit_tensors`] under a
/// frame naming the file, and the policy's placement.
#[cfg(feature = "cache")]
pub fn load_xcit(
    loaded: &crate::data::resources::LoadedResourceSet,
    config: &crate::kits::images::classification::xcit::XCiTContractConfig,
    device: &burn::tensor::Device,
    policy: crate::data::formats::LoadPolicy,
) -> BunsenResult<VisionEncoderModel> {
    crate::kits::support::interop::load_checkpoint_placed(
        loaded,
        crate::kits::images::classification::xcit::pretrained::CHECKPOINT,
        config,
        device,
        policy,
        load_xcit_tensors,
    )
}
