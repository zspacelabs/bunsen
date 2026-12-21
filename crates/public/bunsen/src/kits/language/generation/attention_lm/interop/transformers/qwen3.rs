//! The Qwen3 config conversion.

use std::path::Path;

use crate::{
    blocks::transformers::{
        attention::csa::QkNormPlacement,
        models::language_decoder::LmSparseMoeConfig,
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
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

/// The [`AttentionLmContractConfig`] of a `transformers` `Qwen3ForCausalLM` or
/// `Qwen3MoeForCausalLM` `config.json`: what a `transformers` repo's geometry
/// is.
///
/// As [`qwen3_config`] over the whole file. The head is untied when the file
/// does not say, as `transformers`' `Qwen3Config` defaults it.
///
/// # Errors
/// As [`config_from_str`] and [`qwen3_config`].
pub fn qwen3_config_from_str(json: &str) -> BunsenResult<AttentionLmContractConfig> {
    config_from_str(json, |t| qwen3_config(t, false))
}

/// [`qwen3_config_from_str`] of the `config.json` at `path`; every error
/// names the file.
///
/// # Errors
/// As [`config_from_path`] and [`qwen3_config`].
pub fn qwen3_config_from_path(path: &Path) -> BunsenResult<AttentionLmContractConfig> {
    config_from_path(path, |t| qwen3_config(t, false))
}

/// The [`AttentionLmContractConfig`] of a `transformers` Qwen3 text config: a
/// whole `Qwen3ForCausalLM` `config.json`, or the `text_config` section of a
/// model a Qwen3 is the text model of. `tie_default` is whether the head is
/// tied when the section does not say.
///
/// The sizes, the norm epsilon, the rotary base and scaling
/// ([`TransformersConfigJson::rope`]: none as Qwen3 ships, or the `YaRN` its
/// model cards turn on for long contexts), and whether the head is tied come
/// from the section. Every Qwen3 normalizes its queries and keys per head
/// before the rotary embedding ([`QkNormPlacement::BeforeRope`]), at the
/// norm epsilon. What bunsen's model fixes is checked: `model_type` `qwen3`
/// or `qwen3_moe`, `SiLU`, no attention bias, and no sliding window.
///
/// A `qwen3_moe` section's experts are [`LmSparseMoeConfig`]'s:
/// `num_experts` (as the published checkpoints write it; `transformers` 5
/// writes its alias, `num_local_experts`), `num_experts_per_tok`,
/// `moe_intermediate_size`, and `norm_topk_prob` at `transformers`' default
/// (off) when absent; its sparse layers are
/// [`sparse_step`](AttentionLmContractConfig::sparse_step) and
/// [`dense_layers`](AttentionLmContractConfig::dense_layers)'s,
/// `decoder_sparse_step` and `mlp_only_layers` at `transformers`' defaults
/// (1, none) when absent.
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed),
/// naming the field, when the section lacks one or does not parse;
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported), naming the
/// field and its value, for a model bunsen's Qwen3 is not.
pub fn qwen3_config(
    t: &TransformersConfigJson,
    tie_default: bool,
) -> BunsenResult<AttentionLmContractConfig> {
    let (moe, sparse_step, dense_layers) = match t.str("model_type")? {
        "qwen3" => (None, 1, Vec::new()),
        "qwen3_moe" => (
            Some(
                LmSparseMoeConfig::new(
                    match t.usize_opt("num_experts")? {
                        Some(n) => n,
                        None => t.usize("num_local_experts")?,
                    },
                    t.usize("num_experts_per_tok")?,
                    t.usize("moe_intermediate_size")?,
                )
                .with_norm_top_k(t.bool_or("norm_topk_prob", false)?),
            ),
            t.usize_opt("decoder_sparse_step")?.unwrap_or(1),
            t.usizes_opt("mlp_only_layers")?.unwrap_or_default(),
        ),
        other => {
            return Err(BunsenError::unsupported(format!(
                "config.json: `model_type` is {other:?}, and only \"qwen3\" and \"qwen3_moe\" \
                 are supported"
            )));
        }
    };
    let d = TransformersDecoderSection::read(t)?;
    t.check_eq("hidden_act", d.hidden_act.as_str(), "silu")?;
    t.check_eq("attention_bias", d.attention_bias, false)?;
    t.check_eq("sliding_window", d.sliding_window, None)?;
    let (rope_theta, rope_scaling) = t.rope(None, None)?;
    Ok(AttentionLmContractConfig::new(
        t.usize("vocab_size")?,
        d.hidden_size,
        d.num_hidden_layers,
        d.num_attention_heads,
        d.num_key_value_heads,
        d.head_dim,
        d.intermediate_size,
    )
    .with_rms_eps(d.required_rms_norm_eps(t)?)
    .with_rope_theta(rope_theta)
    .with_rope_scaling(rope_scaling)
    .with_tied_head(t.bool_or("tie_word_embeddings", tie_default)?)
    .with_qk_norm(Some(QkNormPlacement::BeforeRope))
    .with_moe(moe)
    .with_sparse_step(sparse_step)
    .with_dense_layers(dense_layers))
}
