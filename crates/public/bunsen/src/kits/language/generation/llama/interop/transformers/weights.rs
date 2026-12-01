//! Loading a `LlamaForCausalLM` state dict into an `LmDecoderModel`.
use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::FloatDType,
};

use super::llama_rekey;
use crate::{
    blocks::transformers::models::language_decoder::LmDecoderModel,
    data::formats::NamedTensorsApplied,
    errors::BunsenResult,
    kits::support::interop::load_lm_rekeyed,
};

/// Loads tensors named as `transformers`' `LlamaForCausalLM` state dict into
/// `model`: [`load_lm_rekeyed`] under [`llama_rekey`]. Every floating tensor
/// is placed in `dtype` (a load policy's resolution,
/// [`LoadPolicy::resolve`](crate::data::formats::LoadPolicy::resolve)), or,
/// with `None`, in the dtype `model` was built in.
///
/// # Errors
/// As [`load_lm_rekeyed`].
pub fn load_llama_tensors(
    model: &mut LmDecoderModel,
    tensors: impl IntoIterator<Item = PackTensor>,
    dtype: Option<FloatDType>,
) -> BunsenResult<NamedTensorsApplied> {
    load_lm_rekeyed(model, tensors, llama_rekey(), dtype)
}
