//! The Qwen3.5 config conversion.

use std::path::Path;

use crate::{
    blocks::transformers::{
        attention::csa::{
            AttentionOutputGate,
            QkNormPlacement,
        },
        embedding::{
            RopeScaling,
            RotaryDirection,
        },
        models::language_decoder::LmSparseMoeConfig,
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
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

/// The [`HybridLmContractConfig`] of a `transformers` Qwen3.5 `config.json`: a
/// `Qwen3_5ForConditionalGeneration`'s (`model_type` `qwen3_5`, read from its
/// `text_config`; its vision tower is not part of bunsen's model), or a bare
/// text model's (`qwen3_5_text`); and their mixtures of experts'
/// (`qwen3_5_moe`, `qwen3_5_moe_text`), whose experts are
/// [`LmSparseMoeConfig`]'s (`num_experts`, `num_experts_per_tok`,
/// `moe_intermediate_size`, `shared_expert_intermediate_size`), the chosen
/// experts' weights renormalized, as `transformers`' Qwen3.5-MoE always
/// renormalizes them.
///
/// The contract has Qwen3.5's policy, stated: a sigmoid gate per output value
/// from the query projection
/// ([`Elementwise`](AttentionOutputGate::Elementwise), unless
/// `attn_output_gate` is false), the QK-norm before the rotary embedding,
/// `1 + w` norms ([`zero_centered_norms`](HybridLmContractConfig::zero_centered_norms)),
/// a plain embedding, the `DeltaNet`'s write strength unscaled and its gated
/// norm at `rms_norm_eps`, and no peri-norms
/// ([`post_norms`](HybridLmContractConfig::post_norms)).
///
/// The layer kinds come from `layer_types`, or without them from
/// `full_attention_interval` (4 by default) as `transformers` derives them;
/// the rotary share from `rope_parameters.partial_rotary_factor` (0.25 by
/// default); the head is tied as `tie_word_embeddings` says, in the text
/// section or at the top, and untied when neither does.
///
/// What bunsen's model fixes is checked: `SiLU`, no attention bias, no
/// sliding window, the default rotary embedding, an `mrope_section` (text
/// positions are the same on its three axes, so it reduces to one table) that
/// covers the rotated dimensions, no `mlp_only_layers`, a `mamba_ssm_dtype`
/// (the delta rule's state) of `float32`, and `architectures`, when stated,
/// its model type's class (whose layout [`QWEN3_5_TEXT_PREFIXES`](super::QWEN3_5_TEXT_PREFIXES) reads).
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed),
/// naming the field, when the file lacks one or does not parse;
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported), naming the
/// field and its value, for a model bunsen's Qwen3.5 is not.
pub fn qwen3_5_config(c: &TransformersConfigJson) -> BunsenResult<HybridLmContractConfig> {
    let root = c.clone();
    let tie_default = root.bool_or("tie_word_embeddings", false)?;
    let (t, architecture) = match root.str("model_type")? {
        "qwen3_5" => {
            let text = root.section("text_config")?;
            text.check_str("model_type", "qwen3_5_text")?;
            (text, "Qwen3_5ForConditionalGeneration")
        }
        "qwen3_5_moe" => {
            let text = root.section("text_config")?;
            text.check_str("model_type", "qwen3_5_moe_text")?;
            (text, "Qwen3_5MoeForConditionalGeneration")
        }
        "qwen3_5_text" => (root.clone(), "Qwen3_5ForCausalLM"),
        "qwen3_5_moe_text" => (root.clone(), "Qwen3_5MoeForCausalLM"),
        other => {
            return Err(BunsenError::unsupported(format!(
                "config.json: `model_type` is {other:?}, not a Qwen3.5"
            )));
        }
    };
    let moe = match t.usize_opt("num_experts")? {
        Some(n_experts) => Some(
            LmSparseMoeConfig::new(
                n_experts,
                t.usize("num_experts_per_tok")?,
                t.usize("moe_intermediate_size")?,
            )
            .with_norm_top_k(true)
            .with_d_shared(Some(t.usize("shared_expert_intermediate_size")?)),
        ),
        None => None,
    };
    // The tensors sit under the prefix the class lays them out at
    // (`QWEN3_5_TEXT_PREFIXES`); a config whose class is not its model type's
    // lays them out otherwise.
    if let Some(architectures) = root.strs_opt("architectures")? {
        root.check_eq(
            "architectures",
            architectures,
            vec![architecture.to_string()],
        )?;
    }
    // The delta rule's state is f32; a model that keeps it narrower would
    // decode otherwise.
    if let Some(dtype) = t.str_opt("mamba_ssm_dtype")? {
        t.check_eq("mamba_ssm_dtype", dtype, "float32")?;
    }
    let d = TransformersDecoderSection::read(&t)?;
    t.check_eq("hidden_act", d.hidden_act.as_str(), "silu")?;
    t.check_eq("attention_bias", d.attention_bias, false)?;
    t.check_eq("sliding_window", d.sliding_window, None)?;
    let (rope_theta, rope_scaling) = t.rope(None, None)?;
    t.check_eq("rope_parameters.rope_type", rope_scaling, RopeScaling::None)?;
    let mlp_only = t.usizes("mlp_only_layers").unwrap_or_default();
    t.check_eq("mlp_only_layers", mlp_only, Vec::new())?;

    let rope = t.section_opt("rope_parameters")?;
    let factor = match &rope {
        Some(rope) => rope.f64_opt("partial_rotary_factor")?,
        None => None,
    };
    let factor = match factor {
        Some(f) => f,
        None => t.f64_opt("partial_rotary_factor")?.unwrap_or(0.25),
    };

    let n_layers = d.num_hidden_layers;
    let config = HybridLmContractConfig::new(
        t.usize("vocab_size")?,
        d.hidden_size,
        n_layers,
        d.num_attention_heads,
        d.num_key_value_heads,
        d.head_dim,
        d.intermediate_size,
        t.usize("linear_num_key_heads")?,
        t.usize("linear_num_value_heads")?,
        t.usize("linear_key_head_dim")?,
        t.usize("linear_value_head_dim")?,
    )
    .with_linear_conv_kernel(t.usize_opt("linear_conv_kernel_dim")?.unwrap_or(4))
    .with_beta_scale(1.0)
    .with_linear_norm_eps(None)
    .with_rms_eps(d.required_rms_norm_eps(&t)?)
    .with_embed_scale(None)
    .with_embed_norm_eps(None)
    .with_rope_theta(rope_theta)
    .with_partial_rotary_factor(factor)
    .with_attn_output_gate(
        t.bool_or("attn_output_gate", true)?
            .then_some(AttentionOutputGate::Elementwise),
    )
    .with_zero_centered_norms(true)
    .with_rotary_direction(RotaryDirection::Forward)
    .with_qk_norm_placement(QkNormPlacement::BeforeRope)
    .with_post_norms(false)
    .with_tied_head(t.bool_or("tie_word_embeddings", tie_default)?)
    .with_moe(moe);
    let interval = t.usize_opt("full_attention_interval")?.unwrap_or(4);
    let config = config.with_full_attention_interval(interval);
    let config = match d.hybrid_kinds(&t)? {
        Some(kinds) => config.with_layer_kinds(kinds),
        None => config.with_every_nth_full(),
    };

    if let Some(rope) = &rope
        && let Ok(section) = rope.usizes("mrope_section")
    {
        rope.check_eq(
            "mrope_section.sum",
            section.iter().sum::<usize>(),
            config.rotary_dim() / 2,
        )?;
    }
    Ok(config)
}

/// [`qwen3_5_config`] of a `config.json`'s text.
///
/// # Errors
/// As [`config_from_str`] and [`qwen3_5_config`].
pub fn qwen3_5_config_from_str(json: &str) -> BunsenResult<HybridLmContractConfig> {
    config_from_str(json, qwen3_5_config)
}

/// [`qwen3_5_config`] of the `config.json` at `path`; every error names the
/// file.
///
/// # Errors
/// As [`config_from_path`] and [`qwen3_5_config`].
pub fn qwen3_5_config_from_path(path: &Path) -> BunsenResult<HybridLmContractConfig> {
    config_from_path(path, qwen3_5_config)
}
