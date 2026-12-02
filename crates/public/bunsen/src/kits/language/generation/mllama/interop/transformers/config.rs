//! The config conversion.

use std::path::Path;

use crate::{
    errors::BunsenResult,
    kits::{
        language::generation::{
            llama::{
                LlamaContractConfig,
                interop::transformers::LLAMA_DEFAULT_ROPE_THETA,
            },
            mllama::blocks::{
                MllamaConfig,
                MllamaVisionConfig,
            },
        },
        support::transformers::interop::{
            TransformersConfigJson,
            config_from_path,
            config_from_str,
        },
    },
};

/// The [`MllamaConfig`] of a `transformers` `MllamaForConditionalGeneration`
/// `config.json`: as [`mllama_config`] over the whole file.
///
/// # Errors
/// As [`config_from_str`] and [`mllama_config`].
pub fn mllama_config_from_str(json: &str) -> BunsenResult<MllamaConfig> {
    config_from_str(json, mllama_config)
}

/// [`mllama_config_from_str`] of the `config.json` at `path`; every error
/// names the file.
///
/// # Errors
/// As [`config_from_path`] and [`mllama_config`].
pub fn mllama_config_from_path(path: &Path) -> BunsenResult<MllamaConfig> {
    config_from_path(path, mllama_config)
}

/// The [`MllamaConfig`] of a `transformers` Mllama config: its
/// `vision_config` ([`mllama_vision_config`]), its `text_config`
/// ([`mllama_text_config`]) and its cross-attention layers, and its
/// `image_token_index`.
///
/// # Errors
/// As [`mllama_vision_config`] and [`mllama_text_config`];
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for another
/// `model_type`.
pub fn mllama_config(t: &TransformersConfigJson) -> BunsenResult<MllamaConfig> {
    t.expect_str("model_type", "mllama")?;
    let text = t.section("text_config")?;
    Ok(MllamaConfig::new(
        mllama_vision_config(&t.section("vision_config")?)?,
        mllama_text_config(&text)?,
        text.usizes_opt("cross_attention_layers")?
            .unwrap_or_else(|| vec![3, 8, 13, 18, 23, 28, 33, 38]),
        t.usize("image_token_index")?,
    ))
}

/// The text decoder of a `transformers` Mllama config's `text_config`, as a
/// [`LlamaContractConfig`]: the sizes (the head width `hidden_size /
/// num_attention_heads`, as `MllamaTextSelfAttention` has it), the norm
/// epsilon, the rotary base and scaling, and whether the head is tied. What
/// bunsen's model fixes is checked: `model_type` `mllama_text_model`, and
/// `SiLU`.
///
/// # Errors
/// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource),
/// naming the field, when the section lacks one or does not parse;
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported), naming the
/// field and its value, for a model bunsen's Mllama is not.
pub fn mllama_text_config(t: &TransformersConfigJson) -> BunsenResult<LlamaContractConfig> {
    t.expect_str("model_type", "mllama_text_model")?;
    t.expect_str("hidden_act", "silu")?;
    let (theta, scaling) = t.rope(None, Some(LLAMA_DEFAULT_ROPE_THETA))?;
    let hidden = t.usize("hidden_size")?;
    let heads = t.usize("num_attention_heads")?;
    Ok(LlamaContractConfig::new(
        t.usize("vocab_size")?,
        hidden,
        t.usize("num_hidden_layers")?,
        heads,
        t.usize_opt("num_key_value_heads")?.unwrap_or(heads),
        hidden / heads.max(1),
        t.usize("intermediate_size")?,
    )
    .with_rms_eps(t.f64_opt("rms_norm_eps")?.unwrap_or(1e-6))
    .with_rope_theta(theta)
    .with_rope_scaling(scaling)
    .with_tied_head(t.bool_or("tie_word_embeddings", false)?))
}

/// The tile arrangements of a vision config.
#[derive(serde::Deserialize)]
struct Arrangements {
    /// `[h, w]` per arrangement; absent, `transformers`' default.
    supported_aspect_ratios: Option<Vec<[usize; 2]>>,
}

/// The [`MllamaVisionConfig`] of a `transformers` Mllama `config.json`'s
/// `vision_config` section.
///
/// The sizes, the layer counts, the tiles and their arrangements' count, the
/// intermediate layers and the norm epsilon come from the section, at
/// `MllamaVisionConfig`'s defaults where it is silent (3 channels, 4 tiles in
/// 8 arrangements, an epsilon of 1e-5). What bunsen's model fixes is
/// checked: `model_type` `mllama_vision_model`, GELU, and an output width
/// (`vision_output_dim`) the layers make.
///
/// # Errors
/// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource),
/// naming the field, when the section lacks one or does not parse;
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported), naming the
/// field and its value, for a model bunsen's Mllama is not.
pub fn mllama_vision_config(t: &TransformersConfigJson) -> BunsenResult<MllamaVisionConfig> {
    t.expect_str("model_type", "mllama_vision_model")?;
    t.expect_str("hidden_act", "gelu")?;
    let arrangements = t
        .mirror::<Arrangements>()?
        .supported_aspect_ratios
        .map_or(8, |a| a.len());
    let config = MllamaVisionConfig::new(
        t.usize("hidden_size")?,
        t.usize("attention_heads")?,
        t.usize("intermediate_size")?,
        t.usize("num_hidden_layers")?,
        t.usize("num_global_layers")?,
        t.usize("image_size")?,
        t.usize("patch_size")?,
        t.usizes_opt("intermediate_layers_indices")?
            .unwrap_or_else(|| vec![3, 7, 15, 23, 30]),
    )
    .with_n_channels(t.usize_opt("num_channels")?.unwrap_or(3))
    .with_max_tiles(t.usize_opt("max_num_tiles")?.unwrap_or(4))
    .with_n_aspect_ratios(arrangements)
    .with_norm_eps(t.f64_opt("norm_eps")?.unwrap_or(1e-5));
    if let Some(out) = t.usize_opt("vision_output_dim")? {
        t.expect_eq("vision_output_dim", out, config.d_output())?;
    }
    Ok(config)
}
