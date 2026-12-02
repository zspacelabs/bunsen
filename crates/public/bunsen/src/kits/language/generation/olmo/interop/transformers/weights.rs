//! Loading a `transformers` Olmicro checkpoint.
use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::FloatDType,
};

use super::olmicro_rekey;
use crate::{
    blocks::transformers::models::language_decoder::LmDecoderModel,
    data::formats::NamedTensorsApplied,
    errors::BunsenResult,
    kits::support::interop::load_lm_rekeyed,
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
    config: &crate::kits::language::generation::olmo::OlmoContractConfig,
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
