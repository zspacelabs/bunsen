//! The config conversion.

use std::path::Path;

use crate::{
    blocks::transformers::{
        attention::csa::{
            AttentionOutputGate,
            QkNormPlacement,
        },
        embedding::RopeScaling,
        models::language_decoder::LmSparseMoeConfig,
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::{
        language::generation::{
            attention_lm::AttentionLmContractConfig,
            olmo::OlmicroContractConfig,
        },
        support::transformers::interop::{
            TransformersConfigJson,
            TransformersDecoderSection,
            config_from_path,
            config_from_str,
        },
    },
};

/// The [`OlmicroContractConfig`] of a `transformers` Olmicro `config.json`
/// (`model_type` `olmicro`, `OlmicroForCausalLM`; the remote code the
/// checkpoints carry), with `OlmicroConfig`'s defaults for what it leaves
/// out: the linear key and value heads the attention's query heads, the
/// linear key head width the attention's, the value head width twice the
/// key's, the embedding's scale `√hidden_size`, and the layer kinds
/// [`OlmicroContractConfig::default_layer_kinds`].
///
/// The β scale is 2 with `linear_allow_neg_eigval` (its default), else 1;
/// the full attention's output gate is the projected elementwise gate with
/// `use_attention_gate` (its default), else none.
///
/// What bunsen's model fixes is checked: `SiLU`, no attention bias, no
/// positional encoding (`rope_parameters.rope_theta` and `rope_theta` null
/// or absent), the per-head QK-norm (`use_head_qk_norm`; the remote code's
/// other value applies a norm sized to a projection's whole width to each
/// head, and does not run), linear value heads a multiple of the key heads,
/// and `architectures`, when stated, `OlmicroForCausalLM`.
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed),
/// naming the field, when the file lacks one or does not parse;
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported), naming the
/// field and its value, for a model bunsen's Olmicro is not.
pub fn olmicro_config(c: &TransformersConfigJson) -> BunsenResult<OlmicroContractConfig> {
    c.check_str("model_type", "olmicro")?;
    if let Some(architectures) = c.strs_opt("architectures")? {
        c.check_eq(
            "architectures",
            architectures,
            vec!["OlmicroForCausalLM".to_string()],
        )?;
    }
    let d = TransformersDecoderSection::read(c)?;
    c.check_eq("hidden_act", d.hidden_act.as_str(), "silu")?;
    c.check_eq("attention_bias", d.attention_bias, false)?;
    let rope_theta = match c.section_opt("rope_parameters")? {
        Some(rope) => rope.f64_opt("rope_theta")?,
        None => None,
    };
    c.check_eq(
        "rope_parameters.rope_theta",
        rope_theta.or(c.f64_opt("rope_theta")?),
        None,
    )?;
    c.check_eq(
        "use_head_qk_norm",
        c.bool_or("use_head_qk_norm", true)?,
        true,
    )?;

    let n_heads = d.num_attention_heads;
    // `OlmicroConfig`'s head width is 128 where the file is silent, not the
    // section's `hidden_size / num_attention_heads`.
    let head_dim = c.usize_opt("head_dim")?.unwrap_or(128);
    let linear_key_heads = c.usize_opt("linear_num_key_heads")?.unwrap_or(n_heads);
    let linear_value_heads = c.usize_opt("linear_num_value_heads")?.unwrap_or(n_heads);
    let linear_key_dim = c.usize_opt("linear_key_head_dim")?.unwrap_or(head_dim);
    let linear_value_dim = c
        .usize_opt("linear_value_head_dim")?
        .unwrap_or(2 * linear_key_dim);
    c.check_eq(
        "linear_num_value_heads % linear_num_key_heads",
        linear_value_heads % linear_key_heads.max(1),
        0,
    )?;
    let config = OlmicroContractConfig::new(
        c.usize("vocab_size")?,
        d.hidden_size,
        d.num_hidden_layers,
        n_heads,
        d.num_key_value_heads,
        head_dim,
        d.intermediate_size,
        linear_key_heads,
        linear_value_heads,
        linear_key_dim,
        linear_value_dim,
    )
    .with_linear_conv_kernel(c.usize_opt("linear_conv_kernel_dim")?.unwrap_or(4))
    .with_beta_scale(if c.bool_or("linear_allow_neg_eigval", true)? {
        2.0
    } else {
        1.0
    })
    .with_rms_eps(d.rms_norm_eps.unwrap_or(1e-6))
    .with_embed_scale(c.f64_opt("embed_scale")?)
    .with_embed_norm_eps(c.f64_opt("embedding_norm_eps")?.unwrap_or(1e-6))
    .with_attn_output_gate(
        c.bool_or("use_attention_gate", true)?
            .then_some(AttentionOutputGate::ElementwiseProjected),
    )
    .with_tied_head(c.bool_or("tie_word_embeddings", false)?);
    let kinds = d
        .hybrid_kinds(c)?
        .unwrap_or_else(|| OlmicroContractConfig::default_layer_kinds(d.num_hidden_layers));
    Ok(config.with_layer_kinds(kinds))
}

/// [`olmicro_config`] of a `config.json`'s text.
///
/// # Errors
/// As [`config_from_str`] and [`olmicro_config`].
pub fn olmicro_config_from_str(json: &str) -> BunsenResult<OlmicroContractConfig> {
    config_from_str(json, olmicro_config)
}

/// [`olmicro_config`] of the `config.json` at `path`; every error names the
/// file.
///
/// # Errors
/// As [`config_from_path`] and [`olmicro_config`].
pub fn olmicro_config_from_path(path: &Path) -> BunsenResult<OlmicroContractConfig> {
    config_from_path(path, olmicro_config)
}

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
