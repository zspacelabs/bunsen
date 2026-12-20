//! Loading an upstream Video Depth Anything checkpoint.

use alloc::vec::Vec;

use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::Device,
};

use super::{
    check_video_depth_anything_tables,
    video_depth_anything_rekey,
    video_depth_anything_row_splits,
};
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
            split_rows,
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

/// Loads tensors named as an upstream `VideoDepthAnything` state dict into
/// `model`, built from `config` (a
/// [temporal](DepthAnythingContractConfig::temporal) policy): the fused
/// projections split ([`video_depth_anything_row_splits`]), the position
/// tables checked against bunsen's ([`check_video_depth_anything_tables`]),
/// then [`Rekey::apply_to`] under [`video_depth_anything_rekey`] and the
/// encoder's canonical map, mounted at `backbone.encoder.`. What the rekey
/// drops (the mask token, the never-run unit, the position tables) and any
/// name it does not place are in the result's `unused`.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
/// model whose backbone is not a vision encoder; as
/// [`split_rows`], [`check_video_depth_anything_tables`] and
/// [`video_depth_anything_rekey`], and as [`Rekey::apply_to`] when the
/// checkpoint does not load into the model.
pub fn load_video_depth_anything_tensors(
    model: &mut DensePredictionModel,
    config: &DepthAnythingContractConfig,
    tensors: impl IntoIterator<Item = PackTensor>,
) -> BunsenResult<NamedTensorsApplied> {
    let DenseBackbone::VisionEncoder(backbone) = &model.backbone else {
        return Err(BunsenError::unsupported(
            "a Video Depth Anything checkpoint into a dense model whose backbone is not a \
             vision encoder",
        ));
    };
    let canonical = Rekey::keep_rest().mount_canonical("backbone.encoder.", &backbone.encoder);
    let rekey = video_depth_anything_rekey(config)?.then(canonical);
    let tensors: Vec<PackTensor> = split_rows(tensors, &video_depth_anything_row_splits())?;
    check_video_depth_anything_tables(config, &tensors)?;
    rekey.apply_to(model, tensors)
}

/// The model of `loaded`'s upstream Video Depth Anything checkpoint (its
/// `checkpoint`, a `.pth` state dict), built from `config`: the file's
/// precision, or wider as `policy` asks; the generic
/// [`load_checkpoint_placed`](crate::kits::support::interop::load_checkpoint_placed)
/// over [`load_video_depth_anything_tensors`].
///
/// # Errors
/// As
/// [`load_checkpoint_placed`](crate::kits::support::interop::load_checkpoint_placed):
/// reading the file, building `config`'s model,
/// [`load_video_depth_anything_tensors`] under a frame naming the file, and
/// the policy's placement.
pub fn load_video_depth_anything(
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
        |model, tensors| load_video_depth_anything_tensors(model, config, tensors),
    )
}
