//! The Llama config conversion.

use std::path::Path;

use crate::{
    errors::BunsenResult,
    kits::{
        language::generation::attention_lm::AttentionLmContractConfig,
        support::transformers::interop::{
            TransformersConfigJson,
            TransformersDecoderSection,
            config_from_path,
            config_from_str,
        },
    },
};

/// The rotary base a Llama `config.json` that names none has:
/// `transformers`' `LlamaConfig` default, which Llama 2's rely on.
pub const LLAMA_DEFAULT_ROPE_THETA: f64 = 10_000.0;

/// The [`AttentionLmContractConfig`] of a `transformers` `LlamaForCausalLM`
/// `config.json`: as [`llama_config`] over the whole file.
///
/// # Errors
/// As [`config_from_str`] and [`llama_config`].
pub fn llama_config_from_str(json: &str) -> BunsenResult<AttentionLmContractConfig> {
    config_from_str(json, llama_config)
}

/// [`llama_config_from_str`] of the `config.json` at `path`; every error
/// names the file.
///
/// # Errors
/// As [`config_from_path`] and [`llama_config`].
pub fn llama_config_from_path(path: &Path) -> BunsenResult<AttentionLmContractConfig> {
    config_from_path(path, llama_config)
}

/// The [`AttentionLmContractConfig`] of a `transformers` Llama config: as
/// [`llama_config_section`] of a `model_type` `llama` section.
///
/// # Errors
/// As [`llama_config_section`].
pub fn llama_config(t: &TransformersConfigJson) -> BunsenResult<AttentionLmContractConfig> {
    llama_config_section(t, "llama")
}

/// The [`AttentionLmContractConfig`] of a `transformers` Llama-line text
/// section whose `model_type` is `model_type`: a whole `LlamaForCausalLM`
/// `config.json` (`llama`, [`llama_config`]), or the `text_config` of a
/// model a Llama is the text model of (`mllama_text_model`, Mllama's).
///
/// The sizes ([`TransformersDecoderSection`]), the norm epsilon, the rotary
/// base and scaling ([`TransformersConfigJson::rope`]: none, `linear`,
/// `llama3` or `yarn`), and whether the head is tied come from the section,
/// at `LlamaConfig`'s defaults where it is silent: as many key/value heads as
/// query heads, a head width of `hidden_size / num_attention_heads`, an
/// epsilon of 1e-6, a base of [`LLAMA_DEFAULT_ROPE_THETA`], and a head of its
/// own. A Llama has no QK-norm and no experts: the contract's defaults. What
/// bunsen's model fixes is checked: the `model_type`, `SiLU`, and no
/// attention or MLP bias.
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed),
/// naming the field, when the section lacks one or does not parse;
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported), naming the
/// field and its value, for a model bunsen's Llama is not (another rotary
/// scaling among them).
pub fn llama_config_section(
    t: &TransformersConfigJson,
    model_type: &str,
) -> BunsenResult<AttentionLmContractConfig> {
    t.check_str("model_type", model_type)?;
    let d = TransformersDecoderSection::read(t)?;
    t.check_eq("hidden_act", d.hidden_act.as_str(), "silu")?;
    t.check_eq("attention_bias", d.attention_bias, false)?;
    t.check_eq("mlp_bias", t.bool_or("mlp_bias", false)?, false)?;
    let (theta, scaling) = t.rope(None, Some(LLAMA_DEFAULT_ROPE_THETA))?;
    Ok(AttentionLmContractConfig::new(
        t.usize("vocab_size")?,
        d.hidden_size,
        d.num_hidden_layers,
        d.num_attention_heads,
        d.num_key_value_heads,
        d.head_dim,
        d.intermediate_size,
    )
    .with_rms_eps(d.rms_norm_eps.unwrap_or(1e-6))
    .with_rope_theta(theta)
    .with_rope_scaling(scaling)
    .with_tied_head(t.bool_or("tie_word_embeddings", false)?))
}
