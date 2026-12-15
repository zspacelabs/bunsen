//! Loading a timm `ViT` checkpoint.
use alloc::vec::Vec;

use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::Device,
};

use super::{
    vit_gated_rekey,
    vit_gated_row_splits,
    vit_rekey,
    vit_row_splits,
};
use crate::{
    blocks::transformers::{
        mlp::TransformerFeedForward,
        models::vision_encoder::VisionEncoderModel,
    },
    burner::module::{
        CanonicalKeys,
        Rekey,
    },
    data::{
        formats::{
            LoadPolicy,
            NamedTensorsApplied,
            split_rows,
        },
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::{
        images::classification::vit::{
            ViTContractConfig,
            interop::openai_clip::{
                is_openai_clip,
                load_openai_clip_tensors,
            },
            pretrained::CHECKPOINT,
        },
        support::interop::load_checkpoint_placed,
    },
};

/// Loads tensors named as timm's `VisionTransformer` state dict into
/// `model`: [`load_vit_kin_tensors`] under [`vit_rekey`]; for a model whose
/// MLP is gated, the same under [`vit_gated_row_splits`] and
/// [`vit_gated_rekey`]. A checkpoint in `OpenAI` CLIP's layout
/// ([`is_openai_clip`]) goes through [`load_openai_clip_tensors`] instead, as
/// timm's `checkpoint_filter_fn` converts it.
///
/// # Errors
/// As [`split_rows`], and as [`Rekey::apply_to`] when the checkpoint does not
/// load into the model.
pub fn load_vit_tensors(
    model: &mut VisionEncoderModel,
    tensors: impl IntoIterator<Item = PackTensor>,
) -> BunsenResult<NamedTensorsApplied> {
    let tensors: Vec<PackTensor> = tensors.into_iter().collect();
    if is_openai_clip(tensors.iter().map(|t| t.name.as_str())) {
        return load_openai_clip_tensors(model, tensors);
    }
    let gated = model
        .stack
        .decoder()
        .and_then(|stack| stack.layers.first())
        .is_some_and(|layer| matches!(layer.mlp.branch, TransformerFeedForward::Gated(_)));
    if !gated {
        return load_vit_kin_tensors(model, tensors, vit_rekey());
    }
    let tensors = split_rows(tensors, &vit_gated_row_splits())?;
    vit_gated_rekey()
        .then(model.canonical_rekey())
        .apply_to(model, tensors)
}

/// Loads tensors named as a timm `ViT` kin's state dict (`ViT`'s own, or
/// `BEiT`'s, `CaiT`'s, `XCiT`'s) into `model`: the fused `qkv` projections
/// split by rows ([`vit_row_splits`]), then [`Rekey::apply_to`] under the
/// family's `rekey` and the model's canonical map. The one tensor load the
/// kin share; each family's `load_{kit}_tensors` names its rekey.
///
/// # Errors
/// As [`split_rows`], and as [`Rekey::apply_to`] when the checkpoint does not
/// load into the model.
pub fn load_vit_kin_tensors(
    model: &mut VisionEncoderModel,
    tensors: impl IntoIterator<Item = PackTensor>,
    rekey: Rekey,
) -> BunsenResult<NamedTensorsApplied> {
    let tensors = split_rows(tensors, &vit_row_splits())?;
    rekey.then(model.canonical_rekey()).apply_to(model, tensors)
}

/// The model of `loaded`'s timm checkpoint (its `checkpoint`: a
/// `model.safetensors`, or an older repo's `pytorch_model.bin`, as its
/// format says), built from `config`: the file's precision, or wider as
/// `policy` asks; the generic
/// [`load_checkpoint_placed`](crate::kits::support::interop::load_checkpoint_placed)
/// over [`load_vit_tensors`].
///
/// # Errors
/// As
/// [`load_checkpoint_placed`](crate::kits::support::interop::load_checkpoint_placed):
/// reading the file, building `config`'s model, [`load_vit_tensors`] under a
/// frame naming the file, and the policy's placement.
#[cfg(feature = "cache")]
pub fn load_vit(
    loaded: &LoadedResourceSet,
    config: &ViTContractConfig,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<VisionEncoderModel> {
    load_checkpoint_placed(loaded, CHECKPOINT, config, device, policy, load_vit_tensors)
}

/// `model`, with `loaded`'s timm checkpoint (its `checkpoint`: a
/// `model.safetensors`, or an older repo's `pytorch_model.bin`, as its
/// format says) read into it: the file's precision, or wider as `policy`
/// asks, placed as [`load_vit`] places, its conv blocks' norms in f32 where
/// narrower
/// ([`ConvBlock2d::widen_norms`](crate::blocks::conv::ConvBlock2d::widen_norms)).
/// For a model a caller built itself; [`load_vit`] builds one from a config.
///
/// # Errors
/// As [`SafetensorsCheckpoint::tensors`](crate::data::formats::SafetensorsCheckpoint::tensors)
/// or [`read_pytorch_tensors`](crate::data::formats::read_pytorch_tensors)
/// reading the file; otherwise as [`load_vit_tensors`], under a frame naming
/// the file, and [`LoadPolicy::place`](crate::data::formats::LoadPolicy::place).
#[cfg(feature = "cache")]
pub fn load_vit_into(
    loaded: &LoadedResourceSet,
    mut model: VisionEncoderModel,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<VisionEncoderModel> {
    use burn::tensor::FloatDType;

    use crate::{
        blocks::conv::ConvBlock2d,
        errors::ResultContext,
        kits::{
            images::classification::vit::pretrained::CHECKPOINT,
            support::interop::checkpoint_tensors,
        },
    };
    load_vit_tensors(&mut model, checkpoint_tensors(loaded, CHECKPOINT)?)
        .with_context(|| format!("loading {}'s {CHECKPOINT}", loaded.map.name))?;
    let model = policy.place(model, device, |_| true)?;
    Ok(ConvBlock2d::widen_norms(model, FloatDType::F32))
}
