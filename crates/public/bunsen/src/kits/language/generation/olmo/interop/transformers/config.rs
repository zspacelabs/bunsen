//! The config conversion.

use std::path::Path;

use crate::{
    blocks::transformers::embedding::RopeScaling,
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::{
        language::generation::olmo::{
            OlmicroContractConfig,
            OlmicroLayerKind,
            OlmoeContractConfig,
            OlmoeSparseMoeConfig,
        },
        support::transformers::interop::{
            TransformersConfigJson,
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
/// The β scale is 2 with `linear_allow_neg_eigval` (its default), else 1.
///
/// What bunsen's model fixes is checked: `SiLU`, no attention bias, no
/// positional encoding (`rope_parameters.rope_theta` and `rope_theta` null
/// or absent), the per-head QK-norm (`use_head_qk_norm`), the attention's
/// output gate (`use_attention_gate`), linear value heads a multiple of the
/// key heads, and `architectures`, when stated, `OlmicroForCausalLM`.
///
/// # Errors
/// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource),
/// naming the field, when the file lacks one or does not parse;
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported), naming the
/// field and its value, for a model bunsen's Olmicro is not.
pub fn olmicro_config(c: &TransformersConfigJson) -> BunsenResult<OlmicroContractConfig> {
    c.expect_str("model_type", "olmicro")?;
    if let Some(architectures) = c.strs_opt("architectures")? {
        c.expect_eq(
            "architectures",
            architectures,
            vec!["OlmicroForCausalLM".to_string()],
        )?;
    }
    c.expect_eq("hidden_act", c.str("hidden_act")?, "silu")?;
    c.expect_eq("attention_bias", c.bool_or("attention_bias", false)?, false)?;
    let rope_theta = match c.section_opt("rope_parameters")? {
        Some(rope) => rope.f64_opt("rope_theta")?,
        None => None,
    };
    c.expect_eq(
        "rope_parameters.rope_theta",
        rope_theta.or(c.f64_opt("rope_theta")?),
        None,
    )?;
    c.expect_eq(
        "use_head_qk_norm",
        c.bool_or("use_head_qk_norm", true)?,
        true,
    )?;
    c.expect_eq(
        "use_attention_gate",
        c.bool_or("use_attention_gate", true)?,
        true,
    )?;

    let d_model = c.usize("hidden_size")?;
    let n_layers = c.usize("num_hidden_layers")?;
    let n_heads = c.usize("num_attention_heads")?;
    let head_dim = c.usize_opt("head_dim")?.unwrap_or(128);
    let linear_key_heads = c.usize_opt("linear_num_key_heads")?.unwrap_or(n_heads);
    let linear_value_heads = c.usize_opt("linear_num_value_heads")?.unwrap_or(n_heads);
    let linear_key_dim = c.usize_opt("linear_key_head_dim")?.unwrap_or(head_dim);
    let linear_value_dim = c
        .usize_opt("linear_value_head_dim")?
        .unwrap_or(2 * linear_key_dim);
    c.expect_eq(
        "linear_num_value_heads % linear_num_key_heads",
        linear_value_heads % linear_key_heads.max(1),
        0,
    )?;
    let config = OlmicroContractConfig::new(
        c.usize("vocab_size")?,
        d_model,
        n_layers,
        n_heads,
        c.usize_opt("num_key_value_heads")?.unwrap_or(n_heads),
        head_dim,
        c.usize("intermediate_size")?,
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
    .with_rms_eps(c.f64_opt("rms_norm_eps")?.unwrap_or(1e-6))
    .with_embed_scale(c.f64_opt("embed_scale")?)
    .with_embed_norm_eps(c.f64_opt("embedding_norm_eps")?.unwrap_or(1e-6))
    .with_tied_head(c.bool_or("tie_word_embeddings", false)?);
    let kinds = match c.strs_opt("layer_types")? {
        Some(types) => {
            c.expect_eq("layer_types.len", types.len(), n_layers)?;
            types
                .iter()
                .map(|kind| match kind.as_str() {
                    "linear_attention" => Ok(OlmicroLayerKind::Linear),
                    "full_attention" => Ok(OlmicroLayerKind::Full),
                    other => Err(BunsenError::unsupported(format!(
                        "config.json: a layer type of {other:?}"
                    ))),
                })
                .collect::<BunsenResult<_>>()?
        }
        None => OlmicroContractConfig::default_layer_kinds(n_layers),
    };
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

/// The [`OlmoeContractConfig`] of a `transformers` `OLMoE` `config.json`
/// (`model_type` `olmoe`, `OlmoeForCausalLM`), with `OlmoeConfig`'s defaults
/// for what it leaves out: the key/value heads the query heads, the head
/// width `hidden_size / num_attention_heads`, `rms_norm_eps` 1e-5 (the 0924
/// checkpoints' configs leave it out), a rotary base of 10⁴, 64 experts, 8
/// per token, `norm_topk_prob` off, and an untied head. The experts' width is
/// `intermediate_size`, and every layer is sparse.
///
/// What bunsen's model fixes is checked: `SiLU`, no attention bias, no
/// q/k/v clamp (`clip_qkv` null or absent), no rotary scaling, and
/// `architectures`, when stated, `OlmoeForCausalLM`.
///
/// # Errors
/// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource),
/// naming the field, when the file lacks one or does not parse;
/// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported), naming the
/// field and its value, for a model bunsen's `OLMoE` is not.
pub fn olmoe_config(c: &TransformersConfigJson) -> BunsenResult<OlmoeContractConfig> {
    c.expect_str("model_type", "olmoe")?;
    if let Some(architectures) = c.strs_opt("architectures")? {
        c.expect_eq(
            "architectures",
            architectures,
            vec!["OlmoeForCausalLM".to_string()],
        )?;
    }
    c.expect_eq("hidden_act", c.str("hidden_act")?, "silu")?;
    c.expect_eq("attention_bias", c.bool_or("attention_bias", false)?, false)?;
    c.expect_eq("clip_qkv", c.f64_opt("clip_qkv")?, None)?;
    let (rope_theta, scaling) = c.rope(None, Some(10_000.0))?;
    if !matches!(scaling, RopeScaling::None) {
        return Err(BunsenError::unsupported(format!(
            "config.json: a rotary scaling of {scaling:?}"
        )));
    }

    let d_model = c.usize("hidden_size")?;
    let n_heads = c.usize("num_attention_heads")?;
    let d_expert = c.usize("intermediate_size")?;
    Ok(OlmoeContractConfig::new(
        c.usize("vocab_size")?,
        d_model,
        c.usize("num_hidden_layers")?,
        n_heads,
        c.usize_opt("num_key_value_heads")?.unwrap_or(n_heads),
        c.usize_opt("head_dim")?.unwrap_or(d_model / n_heads.max(1)),
        d_expert,
    )
    .with_moe(Some(
        OlmoeSparseMoeConfig::new(
            c.usize_opt("num_experts")?.unwrap_or(64),
            c.usize_opt("num_experts_per_tok")?.unwrap_or(8),
            d_expert,
        )
        .with_norm_top_k(c.bool_or("norm_topk_prob", false)?),
    ))
    .with_rms_eps(c.f64_opt("rms_norm_eps")?.unwrap_or(1e-5))
    .with_rope_theta(rope_theta)
    .with_tied_head(c.bool_or("tie_word_embeddings", false)?))
}

/// [`olmoe_config`] of a `config.json`'s text.
///
/// # Errors
/// As [`config_from_str`] and [`olmoe_config`].
pub fn olmoe_config_from_str(json: &str) -> BunsenResult<OlmoeContractConfig> {
    config_from_str(json, olmoe_config)
}

/// [`olmoe_config`] of the `config.json` at `path`; every error names the
/// file.
///
/// # Errors
/// As [`config_from_path`] and [`olmoe_config`].
pub fn olmoe_config_from_path(path: &Path) -> BunsenResult<OlmoeContractConfig> {
    config_from_path(path, olmoe_config)
}
