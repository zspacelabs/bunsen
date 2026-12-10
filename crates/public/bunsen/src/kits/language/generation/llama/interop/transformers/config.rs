//! The config conversion.

use std::path::Path;

use crate::{
    errors::BunsenResult,
    kits::{
        language::generation::llama::LlamaContractConfig,
        support::transformers::interop::{
            TransformersConfigJson,
            config_from_path,
            config_from_str,
        },
    },
};

/// The rotary base a Llama `config.json` that names none has:
/// `transformers`' `LlamaConfig` default, which Llama 2's rely on.
pub const LLAMA_DEFAULT_ROPE_THETA: f64 = 10_000.0;

/// The [`LlamaContractConfig`] of a `transformers` `LlamaForCausalLM`
/// `config.json`: as [`llama_config`] over the whole file.
///
/// # Errors
/// As [`config_from_str`] and [`llama_config`].
pub fn llama_config_from_str(json: &str) -> BunsenResult<LlamaContractConfig> {
    config_from_str(json, llama_config)
}

/// [`llama_config_from_str`] of the `config.json` at `path`; every error
/// names the file.
///
/// # Errors
/// As [`config_from_path`] and [`llama_config`].
pub fn llama_config_from_path(path: &Path) -> BunsenResult<LlamaContractConfig> {
    config_from_path(path, llama_config)
}

/// The [`LlamaContractConfig`] of a `transformers` Llama config.
///
/// The sizes, the norm epsilon, the rotary base and scaling
/// ([`TransformersConfigJson::rope`]: none, `linear`,
/// `llama3` or `yarn`), and whether the
/// head is tied come from the file, at `LlamaConfig`'s defaults where it is
/// silent: as many key/value heads as query heads, a head width of
/// `hidden_size / num_attention_heads`, an epsilon of 1e-6, a base of
/// [`LLAMA_DEFAULT_ROPE_THETA`], and a head of its own. What bunsen's model
/// fixes is checked: `model_type` `llama`, `SiLU`, and no attention or MLP
/// bias.
///
/// # Errors
/// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource),
/// naming the field, when the file lacks one or does not parse;
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported), naming the
/// field and its value, for a model bunsen's Llama is not (another rotary
/// scaling among them).
pub fn llama_config(t: &TransformersConfigJson) -> BunsenResult<LlamaContractConfig> {
    t.expect_str("model_type", "llama")?;
    t.expect_str("hidden_act", "silu")?;
    t.expect_eq("attention_bias", t.bool_or("attention_bias", false)?, false)?;
    t.expect_eq("mlp_bias", t.bool_or("mlp_bias", false)?, false)?;
    let (theta, scaling) = t.rope(None, Some(LLAMA_DEFAULT_ROPE_THETA))?;
    let hidden = t.usize("hidden_size")?;
    let heads = t.usize("num_attention_heads")?;
    Ok(LlamaContractConfig::new(
        t.usize("vocab_size")?,
        hidden,
        t.usize("num_hidden_layers")?,
        heads,
        t.usize_opt("num_key_value_heads")?.unwrap_or(heads),
        t.usize_opt("head_dim")?.unwrap_or(hidden / heads.max(1)),
        t.usize("intermediate_size")?,
    )
    .with_rms_eps(t.f64_opt("rms_norm_eps")?.unwrap_or(1e-6))
    .with_rope_theta(theta)
    .with_rope_scaling(scaling)
    .with_tied_head(t.bool_or("tie_word_embeddings", false)?))
}
