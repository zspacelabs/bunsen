//! Loading a timm `CaiT` checkpoint.

use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::Device,
};

use super::cait_rekey;
use crate::{
    blocks::transformers::models::vision_encoder::VisionEncoderModel,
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
            cait::{
                CaiTContractConfig,
                pretrained::CHECKPOINT,
            },
            vit::interop::timm::load_vit_kin_tensors,
        },
        support::interop::load_checkpoint_placed,
    },
};

/// Loads tensors named as timm's `Cait` state dict into `model`: the vit
/// kit's [`load_vit_kin_tensors`] under [`cait_rekey`].
///
/// # Errors
/// As [`load_vit_kin_tensors`]: splitting the fused projections, or the
/// checkpoint not loading into the model.
pub fn load_cait_tensors(
    model: &mut VisionEncoderModel,
    tensors: impl IntoIterator<Item = PackTensor>,
) -> BunsenResult<NamedTensorsApplied> {
    load_vit_kin_tensors(model, tensors, cait_rekey())
}

/// The model of `loaded`'s timm checkpoint (its `checkpoint`), built from
/// `config`: the file's precision, or wider as `policy` asks; the generic
/// [`load_checkpoint_placed`](crate::kits::support::interop::load_checkpoint_placed)
/// over [`load_cait_tensors`].
///
/// # Errors
/// As
/// [`load_checkpoint_placed`](crate::kits::support::interop::load_checkpoint_placed):
/// reading the file, building `config`'s model, [`load_cait_tensors`] under a
/// frame naming the file, and the policy's placement.
#[cfg(feature = "cache")]
pub fn load_cait(
    loaded: &LoadedResourceSet,
    config: &CaiTContractConfig,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<VisionEncoderModel> {
    load_checkpoint_placed(
        loaded,
        CHECKPOINT,
        config,
        device,
        policy,
        load_cait_tensors,
    )
}
