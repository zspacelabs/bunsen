use super::*;
use crate::{
    blocks::transformers::{
        attention::csa::QkNormPlacement,
        embedding::RopeScaling,
    },
    errors::testing::ErrorMatcher,
    kits::support::transformers::interop::{
        causal_lm_rekey,
        llama_layer_rekey,
    },
};

/// Each `OLMoE` checkpoint name's module path: the pre-norm's two norms, the
/// attention with its QK-norms, the router and each expert's projections,
/// stacked by expert, the embedding, the final norm and the head.
#[test]
fn test_olmoe_rekey() {
    let rekey = causal_lm_rekey(llama_layer_rekey());
    for (name, path) in [
        ("model.embed_tokens.weight", "embedding.weight"),
        ("model.norm.weight", "stack.norm.weight"),
        ("lm_head.weight", "head.proj.weight"),
        (
            "model.layers.3.input_layernorm.weight",
            "stack.layers.3.attn_norm.weight",
        ),
        (
            "model.layers.3.post_attention_layernorm.weight",
            "stack.layers.3.mlp_norm.weight",
        ),
        (
            "model.layers.3.self_attn.k_proj.weight",
            "stack.layers.3.attn.c_k.weight",
        ),
        (
            "model.layers.3.self_attn.o_proj.weight",
            "stack.layers.3.attn.c_proj.weight",
        ),
        (
            "model.layers.3.self_attn.q_norm.weight",
            "stack.layers.3.attn.q_norm.weight",
        ),
        (
            "model.layers.3.self_attn.k_norm.weight",
            "stack.layers.3.attn.k_norm.weight",
        ),
        (
            "model.layers.3.mlp.gate.weight",
            "stack.layers.3.mlp.router.gate.weight",
        ),
    ] {
        assert_eq!(rekey.apply(name).as_deref(), Some(path), "{name}");
    }
    assert_eq!(rekey.apply("mtp.fc.weight"), None);
    let expert = rekey
        .target("model.layers.3.mlp.experts.5.down_proj.weight")
        .unwrap();
    assert!(
        expert.path.starts_with("stack.layers.3.mlp.experts."),
        "{}",
        expert.path
    );
    assert_eq!(expert.part.map(|p| p.index), Some(5));
}

/// The published 0924's `config.json`, as it is: no `rms_norm_eps`, the old
/// `rope_theta`.
const OLMOE_0924: &str = r#"{
  "architectures": ["OlmoeForCausalLM"],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "clip_qkv": null,
  "eos_token_id": 50279,
  "hidden_act": "silu",
  "hidden_size": 2048,
  "initializer_range": 0.02,
  "intermediate_size": 1024,
  "max_position_embeddings": 4096,
  "model_type": "olmoe",
  "norm_topk_prob": false,
  "num_attention_heads": 16,
  "num_experts": 64,
  "num_experts_per_tok": 8,
  "num_hidden_layers": 16,
  "num_key_value_heads": 16,
  "output_router_logits": false,
  "pad_token_id": 1,
  "rope_scaling": null,
  "rope_theta": 10000.0,
  "router_aux_loss_coef": 0.01,
  "tie_word_embeddings": false,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.43.0.dev0",
  "use_cache": true,
  "vocab_size": 50304
}"#;

/// The 0924's geometry, its experts, and `OlmoeConfig`'s epsilon where the
/// file has none; `OLMoE`'s policy stated: the QK-norm over each projection's
/// width at that epsilon, experts in every layer, the rotary embedding
/// unscaled.
#[test]
fn test_olmoe_config() {
    let c = olmoe_config_from_str(OLMOE_0924).unwrap();
    assert_eq!(
        (
            c.n_vocab,
            c.d_model,
            c.n_layers,
            c.n_heads,
            c.n_kv_heads,
            c.head_dim,
        ),
        (50304, 2048, 16, 16, 16, 128)
    );
    let moe = c.moe.as_ref().unwrap();
    assert_eq!((moe.n_experts, moe.top_k, moe.d_expert), (64, 8, 1024));
    assert!(!moe.norm_top_k);
    assert_eq!((c.rms_eps, c.rope_theta), (1e-5, 10_000.0));
    assert!(!c.tied_head);
    assert_eq!(
        (c.qk_norm, c.qk_norm_eps),
        (Some(QkNormPlacement::Projection), None)
    );
    assert!((0..c.n_layers).all(|i| c.is_sparse(i)));
    assert_eq!(c.d_ff, moe.d_expert);
    assert!(matches!(c.rope_scaling, RopeScaling::None));
}

/// `OlmoeConfig`'s defaults for what a config leaves out, and the newer
/// `rope_parameters`.
#[test]
fn test_olmoe_config_defaults() {
    let c = olmoe_config_from_str(
        r#"{"model_type": "olmoe", "hidden_act": "silu", "hidden_size": 64,
            "intermediate_size": 32, "num_attention_heads": 4, "num_hidden_layers": 2,
            "vocab_size": 50, "rope_parameters": {"rope_type": "default", "rope_theta": 500.0}}"#,
    )
    .unwrap();
    assert_eq!((c.n_kv_heads, c.head_dim, c.rms_eps), (4, 16, 1e-5));
    assert_eq!(c.rope_theta, 500.0);
    let moe = c.moe.as_ref().unwrap();
    assert_eq!((moe.n_experts, moe.top_k, moe.norm_top_k), (64, 8, false));
}

/// What the model fixes, refused: a q/k/v clamp, a rotary scaling, an
/// attention bias, another activation, another architecture.
#[test]
fn test_olmoe_config_refusals() {
    for (from, to) in [
        (r#""clip_qkv": null"#, r#""clip_qkv": 8.0"#),
        (
            r#""rope_scaling": null"#,
            r#""rope_scaling": {"rope_type": "linear", "factor": 2.0}"#,
        ),
        (r#""attention_bias": false"#, r#""attention_bias": true"#),
        (r#""hidden_act": "silu""#, r#""hidden_act": "gelu""#),
        (
            r#""architectures": ["OlmoeForCausalLM"]"#,
            r#""architectures": ["FlexOlmoForCausalLM"]"#,
        ),
    ] {
        assert!(OLMOE_0924.contains(from), "{from}");
        ErrorMatcher::unsupported()
            .assert_err(&olmoe_config_from_str(&OLMOE_0924.replace(from, to)));
    }
    ErrorMatcher::unsupported().assert_err(&olmoe_config_from_str(
        &OLMOE_0924.replace(r#""model_type": "olmoe""#, r#""model_type": "olmo2""#),
    ));
}
