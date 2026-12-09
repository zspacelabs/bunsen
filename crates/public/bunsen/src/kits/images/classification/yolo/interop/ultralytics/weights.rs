//! Loading a released YOLO classifier.

use burn::store::burn_pack::Tensor as PackTensor;

use super::yolo_classifier_rekey;
use crate::{
    blocks::images::models::conv_net::ConvNetModel,
    burner::module::CanonicalKeys,
    data::formats::NamedTensorsApplied,
    errors::BunsenResult,
    kits::images::classification::yolo::YoloClassifierContractConfig,
};

/// Loads tensors named as a released YOLO classifier's state dict into
/// `model`, built from `config`: [`Rekey::apply_to`](crate::burner::module::Rekey::apply_to)
/// under [`yolo_classifier_rekey`], then the model's
/// [canonical names](crate::burner::module::CanonicalKeys). Each tensor
/// keeps the dtype it is stored in.
///
/// # Errors
/// As [`yolo_classifier_rekey`], when `config` does not lower; as
/// [`Rekey::apply_to`](crate::burner::module::Rekey::apply_to), when the
/// checkpoint does not load into the model.
pub fn load_yolo_classifier_tensors(
    model: &mut ConvNetModel,
    config: &YoloClassifierContractConfig,
    tensors: impl IntoIterator<Item = PackTensor>,
) -> BunsenResult<NamedTensorsApplied> {
    yolo_classifier_rekey(config)?
        .then(model.canonical_rekey())
        .apply_to(model, tensors)
}

/// The model of `loaded`'s release file (its `checkpoint`), built from
/// `config`: the file's precision (float16), or wider as `policy` asks.
///
/// # Errors
/// As [`load_ultralytics_placed`](crate::kits::images::support::ultralytics::interop::load_ultralytics_placed)
/// and [`load_yolo_classifier_tensors`].
#[cfg(feature = "cache")]
pub fn load_yolo_classifier(
    loaded: &crate::data::resources::LoadedResourceSet,
    config: &YoloClassifierContractConfig,
    device: &burn::tensor::Device,
    policy: crate::data::formats::LoadPolicy,
) -> BunsenResult<ConvNetModel> {
    crate::kits::images::support::ultralytics::interop::load_ultralytics_placed(
        loaded,
        crate::data::builds::CHECKPOINT,
        config,
        device,
        policy,
        |model, tensors| load_yolo_classifier_tensors(model, config, tensors),
    )
}
