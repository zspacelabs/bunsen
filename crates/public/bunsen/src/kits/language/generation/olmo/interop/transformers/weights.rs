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
