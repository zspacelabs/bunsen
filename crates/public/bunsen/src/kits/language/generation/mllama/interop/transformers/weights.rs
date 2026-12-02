//! Loading a `MllamaForConditionalGeneration` state dict.

use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::FloatDType,
};

use super::{
    mllama_rekey,
    mllama_vision_rekey,
};
use crate::{
    burner::module::{
        CanonicalKeys,
        Rekey,
    },
    data::formats::NamedTensorsApplied,
    errors::BunsenResult,
    kits::language::generation::mllama::blocks::{
        Mllama,
        MllamaVisionModel,
    },
};

/// Loads a checkpoint named as the Hub's `MllamaForConditionalGeneration`
/// into `model`, under [`mllama_rekey`]. Every floating tensor lands in
/// `dtype`, or, with `None`, in the dtype `model` was built in.
///
/// # Errors
/// As [`Rekey::load`].
pub fn load_mllama_tensors(
    model: &mut Mllama,
    tensors: impl IntoIterator<Item = PackTensor>,
    dtype: Option<FloatDType>,
) -> BunsenResult<NamedTensorsApplied> {
    let rekey = mllama_rekey().then(model.canonical_rekey());
    rekey.load(model, tensors, dtype)
}

/// Loads the vision encoder's tensors (`vision_model.*`) of a checkpoint
/// named as the Hub's `MllamaForConditionalGeneration` into `model`, under
/// [`mllama_vision_rekey`]; everything else is dropped. Every floating tensor
/// lands in `dtype`, or, with `None`, in the dtype `model` was built in.
///
/// # Errors
/// As [`Rekey::load`].
pub fn load_mllama_vision_tensors(
    model: &mut MllamaVisionModel,
    tensors: impl IntoIterator<Item = PackTensor>,
    dtype: Option<FloatDType>,
) -> BunsenResult<NamedTensorsApplied> {
    let rekey = Rekey::drop_rest()
        .mount("vision_model.", "", mllama_vision_rekey())
        .then(model.canonical_rekey());
    rekey.load(model, tensors, dtype)
}
