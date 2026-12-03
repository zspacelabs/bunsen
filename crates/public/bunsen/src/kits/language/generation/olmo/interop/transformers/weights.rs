//! Loading a `transformers` Olmicro or `OLMoE` checkpoint.
use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::FloatDType,
};

use super::{
    olmicro_rekey,
    olmoe_rekey,
};
use crate::{
    blocks::transformers::models::language_decoder::LmDecoderModel,
    data::formats::NamedTensorsApplied,
    errors::BunsenResult,
    kits::support::interop::{
        check_lm_rekeyed,
        load_lm_rekeyed,
    },
};

/// Loads tensors named as a `transformers` Olmicro state dict into `model`'s
/// [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel):
/// [`load_lm_rekeyed`] under [`olmicro_rekey`], every floating tensor in
/// `dtype` (a load policy's resolution), or, with `None`, in the dtype
/// `model` was built in.
///
/// # Errors
/// As [`load_lm_rekeyed`].
pub fn load_olmicro_tensors(
    model: &mut LmDecoderModel,
    tensors: impl IntoIterator<Item = PackTensor>,
    dtype: Option<FloatDType>,
) -> BunsenResult<NamedTensorsApplied> {
    load_lm_rekeyed(model, tensors, olmicro_rekey(), dtype)
}

/// [`load_olmicro_tensors`]'s check from a checkpoint's header: `tensors`
/// (names, dtypes and shapes, no data) held to `model`, not loaded, as that
/// load would load them ([`check_lm_rekeyed`]).
///
/// # Errors
/// As [`check_lm_rekeyed`].
pub fn check_olmicro_tensors(
    model: &LmDecoderModel,
    tensors: impl IntoIterator<Item = PackTensor>,
) -> BunsenResult<NamedTensorsApplied> {
    check_lm_rekeyed(model, tensors, olmicro_rekey())
}

/// The model of `loaded`'s checkpoint (its `checkpoint`, one file or
/// shards), built from `config`: the weights in the stored dtype (bf16)
/// where `policy` and the device allow it, never f16.
///
/// # Errors
/// As
/// [`load_transformers_lm`](crate::kits::support::transformers::interop::load_transformers_lm)
/// and [`load_olmicro_tensors`].
#[cfg(feature = "cache")]
pub fn load_olmicro(
    loaded: &crate::data::resources::LoadedResourceSet,
    config: &crate::kits::language::generation::olmo::OlmicroContractConfig,
    device: &burn::tensor::Device,
    policy: crate::data::formats::LoadPolicy,
) -> BunsenResult<LmDecoderModel> {
    crate::kits::support::transformers::interop::load_transformers_lm(
        loaded,
        crate::kits::language::generation::olmo::pretrained::CHECKPOINT,
        config,
        device,
        policy,
        |model, tensors, dtype| load_olmicro_tensors(model, tensors, Some(dtype)),
    )
}

/// Loads tensors named as a `transformers` `OLMoE` state dict into `model`'s
/// [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel):
/// [`load_lm_rekeyed`] under [`olmoe_rekey`] (the experts, one tensor per
/// expert, stacked), every floating tensor in `dtype` (a load policy's
/// resolution), or, with `None`, in the dtype `model` was built in.
///
/// # Errors
/// As [`load_lm_rekeyed`].
pub fn load_olmoe_tensors(
    model: &mut LmDecoderModel,
    tensors: impl IntoIterator<Item = PackTensor>,
    dtype: Option<FloatDType>,
) -> BunsenResult<NamedTensorsApplied> {
    load_lm_rekeyed(model, tensors, olmoe_rekey(), dtype)
}

/// [`load_olmoe_tensors`]'s check from a checkpoint's header: `tensors`
/// (names, dtypes and shapes, no data) held to `model`, not loaded, as that
/// load would load them ([`check_lm_rekeyed`]).
///
/// # Errors
/// As [`check_lm_rekeyed`].
pub fn check_olmoe_tensors(
    model: &LmDecoderModel,
    tensors: impl IntoIterator<Item = PackTensor>,
) -> BunsenResult<NamedTensorsApplied> {
    check_lm_rekeyed(model, tensors, olmoe_rekey())
}

/// The model of `loaded`'s `OLMoE` checkpoint (its `checkpoint`, one file or
/// shards), built from `config`: the weights in the stored dtype (bf16, or
/// the 0125 base's f32) where `policy` and the device allow it, never f16.
///
/// # Errors
/// As
/// [`load_transformers_lm`](crate::kits::support::transformers::interop::load_transformers_lm)
/// and [`load_olmoe_tensors`].
#[cfg(feature = "cache")]
pub fn load_olmoe(
    loaded: &crate::data::resources::LoadedResourceSet,
    config: &crate::kits::language::generation::olmo::OlmoeContractConfig,
    device: &burn::tensor::Device,
    policy: crate::data::formats::LoadPolicy,
) -> BunsenResult<LmDecoderModel> {
    crate::kits::support::transformers::interop::load_transformers_lm(
        loaded,
        crate::kits::language::generation::olmo::pretrained::CHECKPOINT,
        config,
        device,
        policy,
        |model, tensors, dtype| load_olmoe_tensors(model, tensors, Some(dtype)),
    )
}
