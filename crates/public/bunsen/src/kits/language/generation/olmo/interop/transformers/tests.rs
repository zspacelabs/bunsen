use super::*;
use crate::{
    blocks::transformers::{
        attention::csa::{
            AttentionOutputGate,
            QkNormPlacement,
        },
        embedding::RopeScaling,
        mixers::HybridMixerKind,
    },
    burner::module::StackPart,
    errors::testing::ErrorMatcher,
    kits::{
        language::generation::olmo::OlmicroContractConfig,
        support::transformers::interop::{
            causal_lm_rekey,
            llama_layer_rekey,
        },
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

/// Each checkpoint name's module path: the peri-norm's four norms, the
/// attention with its gate and QK-norms, the `DeltaNet`'s renames and its
/// joined parts, the embedding and its norm, the final norm and the head.
#[test]
fn test_olmicro_rekey() {
    let rekey = olmicro_rekey();
    for (name, path) in [
        ("model.embed_tokens.weight", "embedding.weight"),
        ("model.embed_norm.weight", "embedding.norm.weight"),
        ("model.norm.weight", "stack.norm.weight"),
        ("lm_head.weight", "head.proj.weight"),
        (
            "model.layers.2.input_layernorm.weight",
            "stack.layers.2.attn_norm.weight",
        ),
        (
            "model.layers.2.post_attention_layernorm.weight",
            "stack.layers.2.attn_post_norm.weight",
        ),
        (
            "model.layers.2.ffn_layernorm.weight",
            "stack.layers.2.mlp_norm.weight",
        ),
        (
            "model.layers.2.post_feedforward_layernorm.weight",
            "stack.layers.2.mlp_post_norm.weight",
        ),
        (
            "model.layers.2.mlp.gate_proj.weight",
            "stack.layers.2.mlp.gate_proj.weight",
        ),
        (
            "model.layers.4.self_attn.q_proj.weight",
            "stack.layers.4.attn.c_q.weight",
        ),
        (
            "model.layers.4.self_attn.o_proj.weight",
            "stack.layers.4.attn.c_proj.weight",
        ),
        (
            "model.layers.4.self_attn.q_norm.weight",
            "stack.layers.4.attn.q_norm.weight",
        ),
        (
            "model.layers.4.self_attn.attn_gate.weight",
            "stack.layers.4.attn.c_gate.weight",
        ),
        (
            "model.layers.0.linear_attn.g_proj.weight",
            "stack.layers.0.attn.in_proj_z.weight",
        ),
        (
            "model.layers.0.linear_attn.a_proj.weight",
            "stack.layers.0.attn.in_proj_a.weight",
        ),
        (
            "model.layers.0.linear_attn.b_proj.weight",
            "stack.layers.0.attn.in_proj_b.weight",
        ),
        (
            "model.layers.0.linear_attn.o_proj.weight",
            "stack.layers.0.attn.out_proj.weight",
        ),
        (
            "model.layers.0.linear_attn.o_norm.weight",
            "stack.layers.0.attn.norm.norm.weight",
        ),
        (
            "model.layers.0.linear_attn.A_log",
            "stack.layers.0.attn.a_log",
        ),
        (
            "model.layers.0.linear_attn.dt_bias",
            "stack.layers.0.attn.dt_bias",
        ),
    ] {
        assert_eq!(rekey.apply(name).as_deref(), Some(path), "{name}");
    }
    assert_eq!(rekey.apply("mtp.fc.weight"), None);

    for (to, parts) in [
        ("in_proj_qkv", ["q_proj", "k_proj", "v_proj"]),
        ("conv1d", ["q_conv1d", "k_conv1d", "v_conv1d"]),
    ] {
        for (slot, part) in parts.iter().enumerate() {
            let target = rekey
                .target(&format!("model.layers.0.linear_attn.{part}.weight"))
                .unwrap();
            assert_eq!(target.path, format!("stack.layers.0.attn.{to}.weight"));
            assert_eq!(
                target.part,
                Some(StackPart {
                    index: 0,
                    slot,
                    slots: 3,
                    stacked: false,
                })
            );
        }
    }
}

/// The published 275M's `config.json`, abridged to what the reader reads.
const OLMICRO_275M: &str = r#"{
  "architectures": ["OlmicroForCausalLM"],
  "attention_bias": false,
  "embed_scale": 25.298221281347036,
  "embedding_norm_eps": 1e-06,
  "eos_token_id": 100257,
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": 640,
  "intermediate_size": 5120,
  "layer_types": [
    "linear_attention", "linear_attention", "linear_attention", "linear_attention",
    "full_attention",
    "linear_attention", "linear_attention", "linear_attention", "linear_attention",
    "full_attention"
  ],
  "linear_allow_neg_eigval": true,
  "linear_conv_kernel_dim": 4,
  "linear_key_head_dim": 128,
  "linear_num_key_heads": 8,
  "linear_num_value_heads": 8,
  "linear_value_head_dim": 256,
  "model_type": "olmicro",
  "num_attention_heads": 8,
  "num_hidden_layers": 10,
  "num_key_value_heads": 8,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {"rope_theta": null},
  "tie_word_embeddings": false,
  "use_attention_gate": true,
  "use_head_qk_norm": true,
  "vocab_size": 100352
}"#;

/// The 275M's geometry, its β scale, its embedding's scale and its layers.
#[test]
fn test_olmicro_config() {
    let c = olmicro_config_from_str(OLMICRO_275M).unwrap();
    assert_eq!(
        (
            c.n_vocab,
            c.d_model,
            c.n_layers,
            c.n_heads,
            c.n_kv_heads,
            c.head_dim,
            c.d_ff
        ),
        (100352, 640, 10, 8, 8, 128, 5120)
    );
    assert_eq!(
        (
            c.linear_key_heads,
            c.linear_value_heads,
            c.linear_key_dim,
            c.linear_value_dim,
            c.linear_conv_kernel
        ),
        (8, 8, 128, 256, 4)
    );
    assert_eq!(c.beta_scale, 2.0);
    assert_eq!(c.embed_scale, Some(25.298221281347036));
    assert_eq!(c.applied_embed_scale(), 25.298221281347036);
    assert!(!c.tied_head);
    assert_eq!(
        c.layer_kinds,
        OlmicroContractConfig::default_layer_kinds(10)
    );
    assert_eq!(c.layer_kinds[4], HybridMixerKind::Full);
    assert_eq!(
        c.attn_output_gate,
        Some(AttentionOutputGate::ElementwiseProjected)
    );
}

/// An ungated attention (`use_attention_gate` false) is the config's: no
/// output gate.
#[test]
fn test_olmicro_config_ungated() {
    let from = r#""use_attention_gate": true"#;
    assert!(OLMICRO_275M.contains(from));
    let c = olmicro_config_from_str(&OLMICRO_275M.replace(from, r#""use_attention_gate": false"#))
        .unwrap();
    assert_eq!(c.attn_output_gate, None);
}

/// The embedding norm's epsilon is `embedding_norm_eps`, apart from
/// `rms_norm_eps`.
#[test]
fn test_olmicro_config_embedding_norm_eps() {
    let from = r#""embedding_norm_eps": 1e-06"#;
    assert!(OLMICRO_275M.contains(from));
    let c = olmicro_config_from_str(&OLMICRO_275M.replace(from, r#""embedding_norm_eps": 1e-05"#))
        .unwrap();
    assert_eq!((c.embed_norm_eps, c.rms_eps), (1e-5, 1e-6));
}

/// `OlmicroConfig`'s defaults for what a config leaves out: the linear
/// geometry from the attention's, `√hidden_size`, the default layer kinds,
/// and β unscaled when `linear_allow_neg_eigval` is false.
#[test]
fn test_olmicro_config_defaults() {
    let c = olmicro_config_from_str(
        r#"{"model_type": "olmicro", "hidden_act": "silu", "hidden_size": 64,
            "intermediate_size": 96, "num_attention_heads": 4, "num_hidden_layers": 6,
            "head_dim": 16, "vocab_size": 50, "linear_allow_neg_eigval": false}"#,
    )
    .unwrap();
    assert_eq!(
        (
            c.n_kv_heads,
            c.linear_key_heads,
            c.linear_value_heads,
            c.linear_key_dim,
            c.linear_value_dim
        ),
        (4, 4, 4, 16, 32)
    );
    assert_eq!(c.beta_scale, 1.0);
    assert_eq!(c.embed_scale, None);
    assert_eq!(c.applied_embed_scale(), 8.0);
    assert_eq!(c.layer_kinds, OlmicroContractConfig::default_layer_kinds(6));
}

/// What the model fixes, refused: rotary positions, a full-width QK-norm,
/// another model type, value heads that are not a multiple of the key
/// heads.
#[test]
fn test_olmicro_config_refusals() {
    for (from, to) in [
        (
            r#""rope_parameters": {"rope_theta": null}"#,
            r#""rope_parameters": {"rope_theta": 10000.0}"#,
        ),
        (
            r#""use_head_qk_norm": true"#,
            r#""use_head_qk_norm": false"#,
        ),
        (
            r#""linear_num_value_heads": 8"#,
            r#""linear_num_value_heads": 12"#,
        ),
        (
            r#""architectures": ["OlmicroForCausalLM"]"#,
            r#""architectures": ["OlmoHybridForCausalLM"]"#,
        ),
    ] {
        assert!(OLMICRO_275M.contains(from), "{from}");
        ErrorMatcher::unsupported()
            .assert_err(&olmicro_config_from_str(&OLMICRO_275M.replace(from, to)));
    }
    ErrorMatcher::unsupported().assert_err(&olmicro_config_from_str(
        &OLMICRO_275M.replace(r#""olmicro""#, r#""olmo_hybrid""#),
    ));
}
