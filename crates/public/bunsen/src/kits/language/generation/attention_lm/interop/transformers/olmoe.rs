//! The `OLMoE` config conversion.

use std::path::Path;

use crate::{
    blocks::transformers::{
        attention::csa::QkNormPlacement,
        embedding::RopeScaling,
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

/// The [`AttentionLmContractConfig`] of a `transformers` `OLMoE`
/// `config.json` (`model_type` `olmoe`, `OlmoeForCausalLM`), with
/// `OlmoeConfig`'s defaults for what it leaves out: the key/value heads the
/// query heads, the head width `hidden_size / num_attention_heads`,
/// `rms_norm_eps` 1e-5 (the 0924 checkpoints' configs leave it out), a rotary
/// base of 10⁴, 64 experts, 8 per token, `norm_topk_prob` off, and an untied
/// head.
///
/// `OLMoE`'s policy is stated: the QK-norm over each projection's whole
/// width, before the split into heads
/// ([`QkNormPlacement::Projection`]), at `rms_norm_eps`; the experts in every
/// layer (a [`sparse_step`](AttentionLmContractConfig::sparse_step) of 1, no
/// [`dense_layers`](AttentionLmContractConfig::dense_layers)), each
/// `intermediate_size` wide, which is also the dense feed-forward's width
/// ([`d_ff`](AttentionLmContractConfig::d_ff)), unused; the rotary embedding
/// unscaled.
///
/// What bunsen's model fixes is checked: `SiLU`, no attention bias, no
/// q/k/v clamp (`clip_qkv` null or absent), no rotary scaling, and
/// `architectures`, when stated, `OlmoeForCausalLM`.
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed),
/// naming the field, when the file lacks one or does not parse;
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported), naming the
/// field and its value, for a model bunsen's `OLMoE` is not.
pub fn olmoe_config(c: &TransformersConfigJson) -> BunsenResult<AttentionLmContractConfig> {
    c.check_str("model_type", "olmoe")?;
    if let Some(architectures) = c.strs_opt("architectures")? {
        c.check_eq(
            "architectures",
            architectures,
            vec!["OlmoeForCausalLM".to_string()],
        )?;
    }
    let d = TransformersDecoderSection::read(c)?;
    c.check_eq("hidden_act", d.hidden_act.as_str(), "silu")?;
    c.check_eq("attention_bias", d.attention_bias, false)?;
    c.check_eq("clip_qkv", c.f64_opt("clip_qkv")?, None)?;
    let (rope_theta, scaling) = c.rope(None, Some(10_000.0))?;
    if !matches!(scaling, RopeScaling::None) {
        return Err(BunsenError::unsupported(format!(
            "config.json: a rotary scaling of {scaling:?}"
        )));
    }

    // The experts' width, which the file must state; the section's
    // `intermediate_size` is the dense feed-forward's, optional beside
    // `num_experts`.
    let d_expert = c.usize("intermediate_size")?;
    Ok(AttentionLmContractConfig::new(
        c.usize("vocab_size")?,
        d.hidden_size,
        d.num_hidden_layers,
        d.num_attention_heads,
        d.num_key_value_heads,
        d.head_dim,
        d_expert,
    )
    .with_qk_norm(Some(QkNormPlacement::Projection))
    .with_qk_norm_eps(None)
    .with_moe(Some(
        LmSparseMoeConfig::new(
            c.usize_opt("num_experts")?.unwrap_or(64),
            c.usize_opt("num_experts_per_tok")?.unwrap_or(8),
            d_expert,
        )
        .with_norm_top_k(c.bool_or("norm_topk_prob", false)?),
    ))
    .with_sparse_step(1)
    .with_dense_layers(Vec::new())
    .with_rms_eps(d.rms_norm_eps.unwrap_or(1e-5))
    .with_rope_theta(rope_theta)
    .with_rope_scaling(RopeScaling::None)
    .with_tied_head(c.bool_or("tie_word_embeddings", false)?))
}

/// [`olmoe_config`] of a `config.json`'s text.
///
/// # Errors
/// As [`config_from_str`] and [`olmoe_config`].
pub fn olmoe_config_from_str(json: &str) -> BunsenResult<AttentionLmContractConfig> {
    config_from_str(json, olmoe_config)
}

/// [`olmoe_config`] of the `config.json` at `path`; every error names the
/// file.
///
/// # Errors
/// As [`config_from_path`] and [`olmoe_config`].
pub fn olmoe_config_from_path(path: &Path) -> BunsenResult<AttentionLmContractConfig> {
    config_from_path(path, olmoe_config)
}
