use super::*;
use crate::{
    blocks::transformers::embedding::RopeScaling,
    burner::module::testing::assert_rekeys,
    errors::testing::ErrorMatcher,
    kits::{
        language::generation::attention_lm::AttentionLmContractConfig,
        support::transformers::interop::{
            causal_lm_rekey,
            llama_layer_rekey,
        },
    },
    support::testing::{
        assert_config_eq,
        testdata,
    },
};

/// `meta-llama/Llama-2-7b-hf`'s `config.json`, as published: no
/// `rope_theta`, no `head_dim`, and `"rope_scaling": null`.
const LLAMA_2_7B: &str = r#"{
  "_name_or_path": "meta-llama/Llama-2-7b-hf",
  "architectures": ["LlamaForCausalLM"],
  "bos_token_id": 1,
  "eos_token_id": 2,
  "hidden_act": "silu",
  "hidden_size": 4096,
  "initializer_range": 0.02,
  "intermediate_size": 11008,
  "max_position_embeddings": 4096,
  "model_type": "llama",
  "num_attention_heads": 32,
  "num_hidden_layers": 32,
  "num_key_value_heads": 32,
  "pretraining_tp": 1,
  "rms_norm_eps": 1e-05,
  "rope_scaling": null,
  "tie_word_embeddings": false,
  "torch_dtype": "float16",
  "transformers_version": "4.31.0.dev0",
  "use_cache": true,
  "vocab_size": 32000
}"#;

/// `transformers`' checkpoint names onto the model's: each layer's norms,
/// projections and `SwiGLU`, the embedding, the final norm and the head; an
/// `lm_head` bias and the old rotary buffers are dropped.
#[test]
fn test_llama_rekey() {
    assert_rekeys(
        &causal_lm_rekey(llama_layer_rekey()),
        [
            ("model.embed_tokens.weight", Some("embedding.weight")),
            (
                "model.layers.0.input_layernorm.weight",
                Some("stack.layers.0.attn_norm.weight"),
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                Some("stack.layers.0.mlp_norm.weight"),
            ),
            (
                "model.layers.0.self_attn.q_proj.weight",
                Some("stack.layers.0.attn.c_q.weight"),
            ),
            (
                "model.layers.31.self_attn.o_proj.weight",
                Some("stack.layers.31.attn.c_proj.weight"),
            ),
            (
                "model.layers.3.mlp.gate_proj.weight",
                Some("stack.layers.3.mlp.gate_proj.weight"),
            ),
            (
                "model.layers.3.mlp.down_proj.weight",
                Some("stack.layers.3.mlp.down_proj.weight"),
            ),
            ("model.norm.weight", Some("stack.norm.weight")),
            ("lm_head.weight", Some("head.proj.weight")),
            ("lm_head.bias", None),
        ],
    );
}

/// Llama 2 7B's `config.json`: multi-head, a head width of `hidden_size /
/// num_attention_heads`, and `LlamaConfig`'s rotary base, which the file
/// does not name.
#[test]
fn test_llama_2_config() {
    assert_config_eq(
        "Llama-2-7b-hf",
        &llama_config_from_str(LLAMA_2_7B).unwrap(),
        &AttentionLmContractConfig::new(32000, 4096, 32, 32, 32, 128, 11008)
            .with_rms_eps(1e-5)
            .with_rope_theta(LLAMA_DEFAULT_ROPE_THETA)
            .with_tied_head(false),
    );
    // No head count of its own: as many as the query heads.
    let no_kv = LLAMA_2_7B.replace(r#""num_key_value_heads": 32,"#, "");
    assert_eq!(llama_config_from_str(&no_kv).unwrap().n_kv_heads, 32);
}

/// The `llama3` toy's `config.json`, as `transformers` 5 writes it: its
/// scaling in `rope_parameters`, grouped-query, its own head width, tied.
#[test]
fn test_llama3_config() {
    let config =
        llama_config_from_path(&testdata!("llama").join("toy_llama3.config.json")).unwrap();
    assert_config_eq(
        "toy_llama3",
        &config,
        &AttentionLmContractConfig::new(50, 24, 2, 4, 2, 8, 48)
            .with_rms_eps(1e-5)
            .with_rope_theta(10_000.0)
            .with_rope_scaling(RopeScaling::NtkByParts {
                factor: 8.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_context: 1024,
            })
            .with_tied_head(true),
    );
}

/// The `YaRN` toy's `config.json`: `transformers`' defaults for the rest of
/// its scaling, and a head of its own.
#[test]
fn test_yarn_config() {
    let config = llama_config_from_path(&testdata!("llama").join("toy_yarn.config.json")).unwrap();
    assert_config_eq(
        "toy_yarn",
        &config,
        &AttentionLmContractConfig::new(50, 24, 2, 4, 2, 8, 48)
            .with_rms_eps(1e-5)
            .with_rope_theta(10_000.0)
            .with_rope_scaling(RopeScaling::yarn(4.0, 2048))
            .with_tied_head(false),
    );
}

/// What bunsen's Llama is not: another model type, another activation, an
/// attention or MLP bias, another rotary scaling.
#[test]
fn test_llama_config_refuses_other_models() {
    for (from, to, field) in [
        (
            r#""model_type": "llama""#,
            r#""model_type": "mistral""#,
            "model_type",
        ),
        (
            r#""hidden_act": "silu""#,
            r#""hidden_act": "gelu""#,
            "hidden_act",
        ),
        (
            r#""pretraining_tp": 1,"#,
            r#""pretraining_tp": 1, "attention_bias": true,"#,
            "attention_bias",
        ),
        (
            r#""pretraining_tp": 1,"#,
            r#""pretraining_tp": 1, "mlp_bias": true,"#,
            "mlp_bias",
        ),
        (
            r#""rope_scaling": null"#,
            r#""rope_scaling": {"rope_type": "dynamic", "factor": 4.0}"#,
            "dynamic",
        ),
    ] {
        let json = LLAMA_2_7B.replace(from, to);
        assert_ne!(json, LLAMA_2_7B, "{field}");
        ErrorMatcher::unsupported()
            .message_contains(field)
            .assert_err(&llama_config_from_str(&json));
    }
}
