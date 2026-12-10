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
    kits::support::interop::{
        check_lm_rekeyed,
        load_lm_rekeyed,
    },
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

/// [`load_llama_tensors`]'s check from a checkpoint's header: `tensors` (names,
/// dtypes and shapes, no data) held to `model`, not loaded, as that load
/// would load them ([`check_lm_rekeyed`]).
///
/// # Errors
/// As [`check_lm_rekeyed`].
pub fn check_llama_tensors(
    model: &LmDecoderModel,
    tensors: impl IntoIterator<Item = PackTensor>,
) -> BunsenResult<NamedTensorsApplied> {
    check_lm_rekeyed(model, tensors, llama_rekey())
}

/// The model of `loaded`'s checkpoint (its `checkpoint`, one file or
/// shards), built from `config`: the weights in the stored dtype (bf16 from
/// Llama 3 on) where `policy` and the device allow it, never f16 (Llama 2's
/// stored dtype), whose range a bf16-trained model's activations exceed.
///
/// # Errors
/// As
/// [`load_transformers_lm`](crate::kits::support::transformers::interop::load_transformers_lm)
/// and [`load_llama_tensors`].
#[cfg(feature = "cache")]
pub fn load_llama(
    loaded: &crate::data::resources::LoadedResourceSet,
    config: &crate::kits::language::generation::llama::LlamaContractConfig,
    device: &burn::tensor::Device,
    policy: crate::data::formats::LoadPolicy,
) -> BunsenResult<LmDecoderModel> {
    crate::kits::support::transformers::interop::load_transformers_lm(
        loaded,
        crate::kits::language::generation::llama::pretrained::CHECKPOINT,
        config,
        device,
        policy,
        |model, tensors, dtype| load_llama_tensors(model, tensors, Some(dtype)),
    )
}
