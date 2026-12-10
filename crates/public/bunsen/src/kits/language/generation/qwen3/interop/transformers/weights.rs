//! Loading a `Qwen3ForCausalLM` state dict into an `LmDecoderModel`.
use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::FloatDType,
};

use super::qwen3_rekey;
use crate::{
    blocks::transformers::models::language_decoder::LmDecoderModel,
    data::formats::NamedTensorsApplied,
    errors::BunsenResult,
    kits::support::interop::{
        check_lm_rekeyed,
        load_lm_rekeyed,
    },
};

/// Loads tensors named as `transformers`' `Qwen3ForCausalLM` state dict into
/// `model`'s
/// [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel):
/// [`load_lm_rekeyed`] under [`qwen3_rekey`]. Every floating tensor is placed
/// in `dtype` (a load policy's resolution,
/// [`LoadPolicy::resolve`](crate::data::formats::LoadPolicy::resolve)), or,
/// with `None`, in the dtype `model` was built in. A freshly built model's
/// parameters are lazy, so they are never materialized in the build dtype
/// first. The checkpoints ship `bf16`, which not every backend computes in.
///
/// # Errors
/// As [`load_lm_rekeyed`].
pub fn load_qwen3_tensors(
    model: &mut LmDecoderModel,
    tensors: impl IntoIterator<Item = PackTensor>,
    dtype: Option<FloatDType>,
) -> BunsenResult<NamedTensorsApplied> {
    load_lm_rekeyed(model, tensors, qwen3_rekey(), dtype)
}

/// [`load_qwen3_tensors`]'s check from a checkpoint's header: `tensors` (names,
/// dtypes and shapes, no data) held to `model`, not loaded, as that load
/// would load them ([`check_lm_rekeyed`]).
///
/// # Errors
/// As [`check_lm_rekeyed`].
pub fn check_qwen3_tensors(
    model: &LmDecoderModel,
    tensors: impl IntoIterator<Item = PackTensor>,
) -> BunsenResult<NamedTensorsApplied> {
    check_lm_rekeyed(model, tensors, qwen3_rekey())
}

/// The model of `loaded`'s checkpoint (its `checkpoint`, one file or
/// shards), built from `config`: the weights in the stored dtype (bf16)
/// where `policy` and the device allow it, never f16, which overflows
/// Qwen3's activations.
///
/// # Errors
/// As
/// [`load_transformers_lm`](crate::kits::support::transformers::interop::load_transformers_lm)
/// and [`load_qwen3_tensors`].
#[cfg(feature = "cache")]
pub fn load_qwen3(
    loaded: &crate::data::resources::LoadedResourceSet,
    config: &crate::kits::language::generation::qwen3::Qwen3ContractConfig,
    device: &burn::tensor::Device,
    policy: crate::data::formats::LoadPolicy,
) -> BunsenResult<LmDecoderModel> {
    crate::kits::support::transformers::interop::load_transformers_lm(
        loaded,
        crate::kits::language::generation::qwen3::pretrained::CHECKPOINT,
        config,
        device,
        policy,
        |model, tensors, dtype| load_qwen3_tensors(model, tensors, Some(dtype)),
    )
}
