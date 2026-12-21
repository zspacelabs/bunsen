use super::*;
use crate::{
    blocks::transformers::{
        attention::csa::{
            AttentionOutputGate,
            QkNormPlacement,
        },
        mixers::HybridMixerKind,
        models::language_decoder::LmContractMeta,
    },
    burner::module::StackPart,
    errors::testing::ErrorMatcher,
};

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

/// The 275M's geometry, its β scale, its embedding's scale and its layers,
/// and Olmicro's policy, stated: the gated norm's own epsilon, the
/// embedding's norm, `NoPE`, the QK-norm after the rotary embedding,
/// peri-norms, gains as stored, no experts.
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
    assert_eq!(c.linear_norm_eps, Some(1e-5));
    assert_eq!(c.rms_eps, 1e-6);
    assert_eq!(c.embed_scale, Some(25.298221281347036));
    assert_eq!(c.embed_norm_eps, Some(1e-6));
    assert!(!c.tied_head);
    assert_eq!(c.layer_kinds, olmicro_default_layer_kinds(10));
    assert_eq!(c.layer_kinds[4], HybridMixerKind::Full);
    assert_eq!(
        c.attn_output_gate,
        Some(AttentionOutputGate::ElementwiseProjected)
    );
    assert_eq!(c.partial_rotary_factor, 0.0);
    assert_eq!(c.rotary_dim(), 0);
    assert_eq!(c.qk_norm_placement, QkNormPlacement::AfterRope);
    assert!(c.post_norms);
    assert!(!c.zero_centered_norms);
    assert!(c.moe.is_none());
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
    assert_eq!((c.embed_norm_eps, c.rms_eps), (Some(1e-5), 1e-6));
}

/// `OlmicroConfig`'s defaults for what a config leaves out: the linear
/// geometry from the attention's, the embedding's scale `√hidden_size` and
/// its norm's epsilon 1e-6, the default layer kinds, and β unscaled when
/// `linear_allow_neg_eigval` is false.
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
    assert_eq!(c.embed_scale, Some(8.0));
    assert_eq!(c.embed_norm_eps, Some(1e-6));
    assert_eq!(c.layer_kinds, olmicro_default_layer_kinds(6));
}

/// Without `layer_types`, every fifth layer is full, and the last when that
/// leaves none, as `OlmicroConfig` defaults them; the first layers of a
/// config so read keep their kinds.
#[test]
fn test_olmicro_default_layer_kinds() {
    use HybridMixerKind::{
        Full as F,
        Linear as L,
    };
    assert_eq!(
        olmicro_default_layer_kinds(10),
        [L, L, L, L, F, L, L, L, L, F]
    );
    assert_eq!(olmicro_default_layer_kinds(3), [L, L, F]);
    assert!(olmicro_default_layer_kinds(0).is_empty());
    let c = olmicro_config_from_str(
        r#"{"model_type": "olmicro", "hidden_act": "silu", "hidden_size": 64,
            "intermediate_size": 96, "num_attention_heads": 4, "num_hidden_layers": 7,
            "head_dim": 16, "vocab_size": 50}"#,
    )
    .unwrap();
    assert_eq!(c.layer_kinds, olmicro_default_layer_kinds(7));
    assert_eq!(c.kinds(), olmicro_default_layer_kinds(7));
    assert_eq!(c.first_layers(5).layer_kinds, [L, L, L, L, F]);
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
