//! Loading a `transformers` Depth Anything checkpoint.

use alloc::vec::Vec;

use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::Device,
};

use super::depth_anything_rekey;
use crate::{
    blocks::images::models::dense_prediction::{
        DenseBackbone,
        DensePredictionModel,
    },
    burner::module::Rekey,
    data::{
        formats::{
            LoadPolicy,
            NamedTensorsApplied,
        },
        resources::LoadedResourceSet,
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::{
        images::depth::depth_anything::{
            DepthAnythingContractConfig,
            pretrained::CHECKPOINT,
        },
        support::interop::load_checkpoint_placed,
    },
};

/// Loads tensors named as a `transformers` `DepthAnythingForDepthEstimation`
/// state dict into `model`, built from `config`: [`Rekey::apply_to`] under
/// [`depth_anything_rekey`] and the encoder's canonical map, mounted at
/// `backbone.encoder.`.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
/// model whose backbone is not a vision encoder; as
/// [`depth_anything_rekey`], and as [`Rekey::apply_to`] when the checkpoint
/// does not load into the model.
pub fn load_depth_anything_tensors(
    model: &mut DensePredictionModel,
    config: &DepthAnythingContractConfig,
    tensors: impl IntoIterator<Item = PackTensor>,
) -> BunsenResult<NamedTensorsApplied> {
    let DenseBackbone::VisionEncoder(backbone) = &model.backbone else {
        return Err(BunsenError::unsupported(
            "a Depth Anything checkpoint into a dense model whose backbone is not a vision \
             encoder",
        ));
    };
    let canonical = Rekey::keep_rest().mount_canonical("backbone.encoder.", &backbone.encoder);
    let tensors: Vec<PackTensor> = tensors.into_iter().collect();
    depth_anything_rekey(config)?
        .then(canonical)
        .apply_to(model, tensors)
}

/// The model of `loaded`'s `transformers` checkpoint (its `checkpoint`, a
/// `model.safetensors`), built from `config`: the file's precision, or wider
/// as `policy` asks; the generic
/// [`load_checkpoint_placed`](crate::kits::support::interop::load_checkpoint_placed)
/// over [`load_depth_anything_tensors`].
///
/// # Errors
/// As
/// [`load_checkpoint_placed`](crate::kits::support::interop::load_checkpoint_placed):
/// reading the file, building `config`'s model, [`load_depth_anything_tensors`]
/// under a frame naming the file, and the policy's placement.
pub fn load_depth_anything(
    loaded: &LoadedResourceSet,
    config: &DepthAnythingContractConfig,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<DensePredictionModel> {
    load_checkpoint_placed(
        loaded,
        CHECKPOINT,
        config,
        device,
        policy,
        |model, tensors| load_depth_anything_tensors(model, config, tensors),
    )
}
