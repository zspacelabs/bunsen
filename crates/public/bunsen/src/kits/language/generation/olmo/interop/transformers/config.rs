//! The Olmicro config conversion.

use std::path::Path;

use crate::{
    blocks::transformers::{
        attention::csa::{
            AttentionOutputGate,
            QkNormPlacement,
        },
        mixers::HybridMixerKind,
    },
    errors::BunsenResult,
    kits::{
        language::generation::hybrid_lm::HybridLmContractConfig,
        support::transformers::interop::{
            TransformersConfigJson,
            TransformersDecoderSection,
            config_from_path,
            config_from_str,
        },
    },
};

/// `OlmicroConfig`'s layers when it is given no `layer_types`: four linear
/// to one full, every fifth layer full, and the last full when that leaves
/// none.
pub fn olmicro_default_layer_kinds(n: usize) -> Vec<HybridMixerKind> {
    let mut kinds: Vec<HybridMixerKind> = (0..n)
        .map(|i| {
            if i % 5 == 4 {
                HybridMixerKind::Full
            } else {
                HybridMixerKind::Linear
            }
        })
        .collect();
    if !kinds.contains(&HybridMixerKind::Full)
        && let Some(last) = kinds.last_mut()
    {
        *last = HybridMixerKind::Full;
    }
    kinds
}

/// The [`HybridLmContractConfig`] of a `transformers` Olmicro `config.json`
/// (`model_type` `olmicro`, `OlmicroForCausalLM`; the remote code the
/// checkpoints carry), with `OlmicroConfig`'s defaults for what it leaves
/// out: the linear key and value heads the attention's query heads, the
/// linear key head width the attention's, the value head width twice the
/// key's, the embedding's scale `√hidden_size`, the embedding norm's
/// epsilon 1e-6, and the layer kinds [`olmicro_default_layer_kinds`].
///
/// The contract has Olmicro's policy, stated: the `DeltaNet`'s write
/// strength scaled by 2 with `linear_allow_neg_eigval` (its default), else
/// 1, and its gated norm at 1e-5, FLA's fused gated norm's default, whatever
/// `rms_norm_eps`; the embedding scaled, then RMS-normalized at
/// `embedding_norm_eps`; no positional encoding (`NoPE`, a
/// [`partial_rotary_factor`](HybridLmContractConfig::partial_rotary_factor)
/// of 0, so the rotary's base and direction are unused), the QK-norm placed
/// after the rotary embedding, which rotates nothing; the full attention's
/// output gate the projected one per output channel
/// ([`ElementwiseProjected`](AttentionOutputGate::ElementwiseProjected))
/// with `use_attention_gate` (its default), else none; an RMS norm after
/// every sublayer too
/// ([`post_norms`](HybridLmContractConfig::post_norms), peri-norm); gains as
/// stored; no experts.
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
pub fn olmicro_config(c: &TransformersConfigJson) -> BunsenResult<HybridLmContractConfig> {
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
    let embed_scale = c
        .f64_opt("embed_scale")?
        .unwrap_or_else(|| (d.hidden_size as f64).sqrt());
    let kinds = d
        .hybrid_kinds(c)?
        .unwrap_or_else(|| olmicro_default_layer_kinds(d.num_hidden_layers));
    Ok(HybridLmContractConfig::new(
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
    .with_linear_norm_eps(Some(1e-5))
    .with_rms_eps(d.rms_norm_eps.unwrap_or(1e-6))
    .with_embed_scale(Some(embed_scale))
    .with_embed_norm_eps(Some(c.f64_opt("embedding_norm_eps")?.unwrap_or(1e-6)))
    .with_partial_rotary_factor(0.0)
    .with_attn_output_gate(
        c.bool_or("use_attention_gate", true)?
            .then_some(AttentionOutputGate::ElementwiseProjected),
    )
    .with_layer_kinds(kinds)
    .with_zero_centered_norms(false)
    .with_qk_norm_placement(QkNormPlacement::AfterRope)
    .with_post_norms(true)
    .with_tied_head(c.bool_or("tie_word_embeddings", false)?)
    .with_moe(None))
}

/// [`olmicro_config`] of a `config.json`'s text.
///
/// # Errors
/// As [`config_from_str`] and [`olmicro_config`].
pub fn olmicro_config_from_str(json: &str) -> BunsenResult<HybridLmContractConfig> {
    config_from_str(json, olmicro_config)
}

/// [`olmicro_config`] of the `config.json` at `path`; every error names the
/// file.
///
/// # Errors
/// As [`config_from_path`] and [`olmicro_config`].
pub fn olmicro_config_from_path(path: &Path) -> BunsenResult<HybridLmContractConfig> {
    config_from_path(path, olmicro_config)
}
