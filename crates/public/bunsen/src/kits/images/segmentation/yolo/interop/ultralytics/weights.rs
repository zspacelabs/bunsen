//! Loading a released YOLO semantic segmenter.

use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::DType,
};

use super::yolo_semantic_segmenter_rekey;
use crate::{
    blocks::images::models::dense_prediction::DensePredictionModel,
    data::formats::NamedTensorsApplied,
    errors::BunsenResult,
    kits::images::segmentation::yolo::YoloSemanticSegmenterContractConfig,
};

/// Loads tensors named as a released YOLO semantic segmenter's state dict
/// into `model`, built from `config`:
/// [`Rekey::apply_as`](crate::burner::module::Rekey::apply_as) under
/// [`yolo_semantic_segmenter_rekey`]. Each floating tensor is cast to
/// `float_dtype`, or keeps the dtype it is stored in when `None`.
///
/// # Errors
/// As [`yolo_semantic_segmenter_rekey`], when `config` does not lower; as
/// [`Rekey::apply_as`](crate::burner::module::Rekey::apply_as), when the
/// checkpoint does not load into the model.
pub fn load_yolo_semantic_segmenter_tensors(
    model: &mut DensePredictionModel,
    config: &YoloSemanticSegmenterContractConfig,
    tensors: impl IntoIterator<Item = PackTensor>,
    float_dtype: Option<DType>,
) -> BunsenResult<NamedTensorsApplied> {
    yolo_semantic_segmenter_rekey(config)?.apply_as(model, tensors, float_dtype)
}

/// The model of `loaded`'s release file (its `checkpoint`), built from
/// `config`: the file's precision (float16), or wider as `policy` asks.
///
/// # Errors
/// As [`load_ultralytics_placed`](crate::kits::images::support::ultralytics::interop::load_ultralytics_placed)
/// and [`load_yolo_semantic_segmenter_tensors`].
#[cfg(feature = "cache")]
pub fn load_yolo_semantic_segmenter(
    loaded: &crate::data::resources::LoadedResourceSet,
    config: &YoloSemanticSegmenterContractConfig,
    device: &burn::tensor::Device,
    policy: crate::data::formats::LoadPolicy,
) -> BunsenResult<DensePredictionModel> {
    crate::kits::images::support::ultralytics::interop::load_ultralytics_placed(
        loaded,
        crate::data::builds::CHECKPOINT,
        config,
        device,
        policy,
        |model, tensors| load_yolo_semantic_segmenter_tensors(model, config, tensors, None),
    )
}
