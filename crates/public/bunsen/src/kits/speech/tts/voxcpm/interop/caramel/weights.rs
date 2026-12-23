//! Loading and header-checking Caramel-2's model and vocoder files.

use alloc::format;

use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::FloatDType,
};

use super::{
    CARAMEL_VOCODER_WIDTH_TENSOR,
    CaramelConfigMirror,
    caramel_model_rekey,
    caramel_vocoder_rekey,
};
use crate::{
    blocks::signals::DacDecoder,
    burner::module::{
        CanonicalKeys,
        Rekey,
    },
    data::formats::{
        NamedTensorsApplied,
        TensorKeySetError,
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::speech::tts::voxcpm::blocks::{
        VoxCpmModel,
        VoxCpmVocoderConfig,
    },
};

/// `applied`, refused when it left a tensor unused: a release file is read
/// whole.
fn whole(
    applied: NamedTensorsApplied,
    what: &str,
) -> BunsenResult<NamedTensorsApplied> {
    if applied.unused.is_empty() {
        Ok(applied)
    } else {
        Err(BunsenError::from(TensorKeySetError::unexpected(applied.unused)).context(what))
    }
}

/// The map from `model.safetensors`' names onto `model`'s record paths:
/// [`caramel_model_rekey`], then the model's canonical names.
fn model_rekey(model: &VoxCpmModel) -> Rekey {
    caramel_model_rekey(&model.local_encoder).then(model.canonical_rekey())
}

/// Loads every tensor of Caramel-2's `model.safetensors` into `model`: the
/// names mapped ([`caramel_model_rekey`]), every floating tensor in `dtype`,
/// or, when `None`, in the dtype `model` was built in.
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) as
/// [`Rekey::load`] (a parameter no tensor loads, a shape that is not its
/// parameter's); and, with a [`TensorKeySetError`], naming any tensor the
/// model has no parameter for.
pub fn load_caramel_model_tensors(
    model: &mut VoxCpmModel,
    tensors: impl IntoIterator<Item = PackTensor>,
    dtype: Option<FloatDType>,
) -> BunsenResult<NamedTensorsApplied> {
    let rekey = model_rekey(model);
    whole(
        rekey.load(model, tensors, dtype)?,
        "loading Caramel-2's model.safetensors",
    )
}

/// What [`load_caramel_model_tensors`] would do with `tensors`, none of them
/// read: a `model.safetensors` held to `model` from its header alone
/// ([`header_tensors`](crate::data::formats::header_tensors)), every
/// parameter loaded, every shape right, no tensor left over.
///
/// # Errors
/// As [`Rekey::check_load`]; and, with a [`TensorKeySetError`], naming any
/// tensor the model has no parameter for.
pub fn check_caramel_model_tensors(
    model: &VoxCpmModel,
    tensors: impl IntoIterator<Item = PackTensor>,
) -> BunsenResult<NamedTensorsApplied> {
    whole(
        model_rekey(model).check_load(model, tensors)?,
        "checking Caramel-2's model.safetensors",
    )
}

/// The vocoder's config: `config`'s
/// ([`vocoder_config`](CaramelConfigMirror::vocoder_config)) at the width
/// the vocoder file's [`CARAMEL_VOCODER_WIDTH_TENSOR`] gives, `[V, 1, L]`
/// (its data unread).
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) when the file
/// has no such tensor, or its shape is not `[V, 1, feat_dim]`.
pub fn caramel_vocoder_config<'a>(
    config: &CaramelConfigMirror,
    tensors: impl IntoIterator<Item = &'a PackTensor>,
) -> BunsenResult<VoxCpmVocoderConfig> {
    let tensor = tensors
        .into_iter()
        .find(|t| t.name == CARAMEL_VOCODER_WIDTH_TENSOR)
        .ok_or_else(|| {
            BunsenError::from(TensorKeySetError::missing([CARAMEL_VOCODER_WIDTH_TENSOR]))
                .context("reading the width of Caramel-2's vocoder.safetensors")
        })?;
    match tensor.shape.as_slice() {
        &[width, 1, latent] if latent == config.feat_dim && width > 0 => {
            Ok(config.vocoder_config(width))
        }
        shape => Err(BunsenError::malformed(format!(
            "vocoder.safetensors' {CARAMEL_VOCODER_WIDTH_TENSOR} of shape {shape:?}, not [V, 1, {}]",
            config.feat_dim
        ))),
    }
}

/// Loads every tensor of Caramel-2's `vocoder.safetensors` into `decoder`
/// (built by a
/// [`VoxCpmVocoderConfig`](crate::kits::speech::tts::voxcpm::blocks::VoxCpmVocoderConfig)):
/// the names and MLX layouts mapped ([`caramel_vocoder_rekey`]), every
/// floating tensor in `dtype`, or, when `None`, in the dtype `decoder` was
/// built in.
///
/// # Errors
/// As [`load_caramel_model_tensors`].
pub fn load_caramel_vocoder_tensors(
    decoder: &mut DacDecoder,
    tensors: impl IntoIterator<Item = PackTensor>,
    dtype: Option<FloatDType>,
) -> BunsenResult<NamedTensorsApplied> {
    whole(
        caramel_vocoder_rekey().load(decoder, tensors, dtype)?,
        "loading Caramel-2's vocoder.safetensors",
    )
}

/// What [`load_caramel_vocoder_tensors`] would do with `tensors`, none of
/// them read: a `vocoder.safetensors` held to `decoder` from its header
/// alone.
///
/// # Errors
/// As [`check_caramel_model_tensors`].
pub fn check_caramel_vocoder_tensors(
    decoder: &DacDecoder,
    tensors: impl IntoIterator<Item = PackTensor>,
) -> BunsenResult<NamedTensorsApplied> {
    whole(
        caramel_vocoder_rekey().check_load(decoder, tensors)?,
        "checking Caramel-2's vocoder.safetensors",
    )
}
