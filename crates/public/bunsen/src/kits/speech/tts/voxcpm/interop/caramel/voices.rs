//! Reading Caramel-2's `voices.safetensors`.

use alloc::{
    collections::BTreeMap,
    format,
    string::{
        String,
        ToString,
    },
    vec::Vec,
};

use burn::{
    prelude::Device,
    store::{
        bridge,
        burn_pack::Tensor as PackTensor,
    },
    tensor::Tensor,
};

use crate::{
    data::formats::TensorKeySetError,
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
    },
    kits::speech::tts::voxcpm::{
        VoxCpmVoice,
        blocks::{
            VoxCpmKvPrefix,
            VoxCpmModelConfig,
            VoxCpmModelMeta,
        },
    },
};

/// The tensors a voice `{voice}` stores, by their suffix: the base language
/// model's keys and values (`bk`, `bv`), the residual one's (`rk`, `rv`),
/// and the reference latent (`vec`).
pub const CARAMEL_VOICE_TENSORS: [&str; 5] = ["bk", "bv", "rk", "rv", "vec"];

/// A voices file's tensors grouped by voice, each voice's by its suffix.
type VoiceParts = BTreeMap<String, BTreeMap<&'static str, PackTensor>>;

/// `tensors` grouped by voice ([`CARAMEL_VOICE_TENSORS`]), each voice's
/// shapes checked against `config`, none of them read.
///
/// # Errors
/// As [`check_caramel_voices`].
fn checked_voices(
    tensors: impl IntoIterator<Item = PackTensor>,
    config: &VoxCpmModelConfig,
) -> BunsenResult<VoiceParts> {
    let mut voices = VoiceParts::new();
    let mut unexpected = Vec::new();
    for tensor in tensors {
        let part = tensor.name.rsplit_once('.').and_then(|(voice, suffix)| {
            let suffix = CARAMEL_VOICE_TENSORS.into_iter().find(|s| *s == suffix)?;
            (!voice.is_empty()).then(|| (voice.to_string(), suffix))
        });
        match part {
            Some((voice, suffix)) => {
                voices.entry(voice).or_default().insert(suffix, tensor);
            }
            None => unexpected.push(tensor.name),
        }
    }
    let missing: Vec<String> = voices
        .iter()
        .flat_map(|(voice, parts)| {
            CARAMEL_VOICE_TENSORS
                .into_iter()
                .filter(|s| !parts.contains_key(s))
                .map(move |s| format!("{voice}.{s}"))
        })
        .collect();
    if !unexpected.is_empty() || !missing.is_empty() {
        let mut keys = TensorKeySetError::missing(missing);
        keys.unexpected = unexpected;
        return Err(BunsenError::from(keys).context("reading Caramel-2's voices.safetensors"));
    }
    let lm = &config.backbone.lm;
    for parts in voices.values() {
        let t = parts["bk"].shape.as_slice().get(3).copied().unwrap_or(0);
        let base = [lm.n_layers, 1, lm.n_kv_heads, t, lm.head_dim];
        let residual = [
            config.backbone.residual_layers,
            1,
            lm.n_kv_heads,
            t,
            lm.head_dim,
        ];
        let latent = [config.feat_dim()];
        for (suffix, want) in [
            ("bk", &base[..]),
            ("bv", &base[..]),
            ("rk", &residual[..]),
            ("rv", &residual[..]),
            ("vec", &latent[..]),
        ] {
            let tensor = &parts[suffix];
            if tensor.shape.as_slice() != want {
                return Err(BunsenError::malformed(format!(
                    "voices.safetensors' {} of shape {:?}, not {want:?}",
                    tensor.name,
                    tensor.shape.as_slice()
                )));
            }
        }
    }
    Ok(voices)
}

/// Holds a Caramel-2 `voices.safetensors` (`tensors`) to `config` without
/// reading any data (from its header alone,
/// [`header_tensors`](crate::data::formats::header_tensors)), as
/// [`read_caramel_voices`] reads it: every tensor a voice's, every voice
/// whole, every shape right. Returns each voice's positions, `T`, by name.
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed): with a
/// [`TensorKeySetError`], for a tensor not of a voice's form, or a voice
/// without one of its five; for a shape other than
/// [`read_caramel_voices`]' own.
pub fn check_caramel_voices(
    tensors: impl IntoIterator<Item = PackTensor>,
    config: &VoxCpmModelConfig,
) -> BunsenResult<BTreeMap<String, usize>> {
    Ok(checked_voices(tensors, config)?
        .into_iter()
        .map(|(voice, parts)| (voice, parts["bk"].shape.as_slice()[3]))
        .collect())
}

/// Reads every voice of a Caramel-2 `voices.safetensors` (`tensors`), each
/// `{voice}.{bk,bv,rk,rv,vec}` ([`CARAMEL_VOICE_TENSORS`]), into a
/// [`VoxCpmVoice`] on `device`, in its default float, by name.
///
/// The base model's keys and values are `[L, 1, H_kv, T, D]` and the residual
/// one's `[L_res, 1, H_kv, T, D]`, `config`'s layers, key/value heads and head
/// width, over one `T` per voice; they load as stored, each layer's
/// `[1, H_kv, T, D]` the cache layout
/// ([`VoxCpmKvPrefix::write_to`]). The reference latent is `[F]`,
/// `config`'s latent width. Every name and shape is checked before any data
/// is read ([`check_caramel_voices`]).
///
/// # Errors
/// As [`check_caramel_voices`];
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) as a tensor's
/// data does not read.
pub fn read_caramel_voices(
    tensors: impl IntoIterator<Item = PackTensor>,
    config: &VoxCpmModelConfig,
    device: &Device,
) -> BunsenResult<BTreeMap<String, VoxCpmVoice>> {
    checked_voices(tensors, config)?
        .into_iter()
        .map(|(voice, mut parts)| {
            let mut read = |suffix: &str| parts.remove(suffix).expect("every part is there");
            let [bk, bv, rk, rv, latent] = CARAMEL_VOICE_TENSORS.map(&mut read);
            Ok((
                voice,
                VoxCpmVoice {
                    base: VoxCpmKvPrefix {
                        keys: read_tensor(&bk, device)?,
                        values: read_tensor(&bv, device)?,
                    },
                    residual: VoxCpmKvPrefix {
                        keys: read_tensor(&rk, device)?,
                        values: read_tensor(&rv, device)?,
                    },
                    latent: read_tensor(&latent, device)?,
                },
            ))
        })
        .collect()
}

/// A voice's `tensor`, read onto `device` in its default float.
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) when its data
/// does not read.
fn read_tensor<const D: usize>(
    tensor: &PackTensor,
    device: &Device,
) -> BunsenResult<Tensor<D>> {
    let data = bridge::to_data(tensor).or_category_with(BunsenErrorCategory::Malformed, || {
        format!("reading voices.safetensors' {}", tensor.name)
    })?;
    Ok(Tensor::from_data(data, device))
}
