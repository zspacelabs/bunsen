//! Loading tensors under a checkpoint's names.
use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::FloatDType,
};

use crate::{
    blocks::transformers::models::language_decoder::LmDecoderModel,
    burner::module::{
        CanonicalKeys,
        Rekey,
    },
    data::formats::NamedTensorsApplied,
    errors::BunsenResult,
};

/// Loads tensors under a checkpoint's names into `lm`: [`Rekey::load`] under
/// `rekey` (onto the language model's
/// own paths, `embedding.`, `head.`, `stack.`) then its canonical keys; every
/// floating tensor in `dtype`, or, when `None`, the dtype it was built in.
///
/// # Errors
/// As [`Rekey::load`].
pub fn load_lm_rekeyed(
    lm: &mut LmDecoderModel,
    tensors: impl IntoIterator<Item = PackTensor>,
    rekey: Rekey,
    dtype: Option<FloatDType>,
) -> BunsenResult<NamedTensorsApplied> {
    let rekey = rekey.then(lm.canonical_rekey());
    rekey.load(lm, tensors, dtype)
}

/// [`load_lm_rekeyed`]'s check from a checkpoint's header: `tensors`
/// (names, dtypes and shapes, no data:
/// [`header_tensors`](crate::data::formats::header_tensors)) held to `lm` as
/// that load would load them, under `rekey` then `lm`'s canonical keys
/// ([`Rekey::check_load`]); `lm` left as it is.
///
/// # Errors
/// As [`Rekey::check_load`].
pub fn check_lm_rekeyed(
    lm: &LmDecoderModel,
    tensors: impl IntoIterator<Item = PackTensor>,
    rekey: Rekey,
) -> BunsenResult<NamedTensorsApplied> {
    rekey.then(lm.canonical_rekey()).check_load(lm, tensors)
}
