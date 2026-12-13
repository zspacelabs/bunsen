use super::*;
use crate::{
    burner::module::testing::assert_rekeys,
    errors::testing::ErrorMatcher,
    kits::language::generation::qwen3::{
        Qwen3ContractConfig,
        Qwen3SparseMoeConfig,
    },
    support::testing::assert_config_eq,
};

/// `transformers`' Qwen3 decoder-layer names, onto the block's own.
#[test]
fn test_text_layer_rekey() {
    let rekey = text_layer_rekey();
    assert_rekeys(
        &rekey,
        [
            ("input_layernorm.weight", "attn_norm.weight"),
            ("post_attention_layernorm.weight", "mlp_norm.weight"),
            ("self_attn.q_proj.weight", "attn.c_q.weight"),
            ("self_attn.k_proj.weight", "attn.c_k.weight"),
            ("self_attn.v_proj.weight", "attn.c_v.weight"),
            ("self_attn.o_proj.weight", "attn.c_proj.weight"),
            ("self_attn.q_norm.weight", "attn.q_norm.weight"),
            ("self_attn.k_norm.weight", "attn.k_norm.weight"),
            ("mlp.gate_proj.weight", "mlp.gate_proj.weight"),
            ("mlp.down_proj.weight", "mlp.down_proj.weight"),
            ("mlp.gate.weight", "mlp.router.gate.weight"),
            ("mlp.experts.7.up_proj.weight", "mlp.experts.gate_up_proj"),
            ("mlp.experts.7.down_proj.weight", "mlp.experts.down_proj"),
        ],
    );
}

/// `transformers`' checkpoint names onto the model's; an `lm_head` bias is
/// dropped.
#[test]
fn test_qwen3_rekey() {
    let rekey = qwen3_rekey();
    assert_rekeys(
        &rekey,
        [
            ("model.embed_tokens.weight", Some("embedding.weight")),
            (
                "model.layers.0.self_attn.o_proj.weight",
                Some("stack.layers.0.attn.c_proj.weight"),
            ),
            (
                "model.layers.27.self_attn.k_norm.weight",
                Some("stack.layers.27.attn.k_norm.weight"),
            ),
            (
                "model.layers.3.mlp.up_proj.weight",
                Some("stack.layers.3.mlp.up_proj.weight"),
            ),
            ("model.norm.weight", Some("stack.norm.weight")),
            ("lm_head.weight", Some("head.proj.weight")),
            ("lm_head.bias", None),
        ],
    );
}

macro_rules! config_json {
    ($name:literal) => {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/testdata/qwen3/",
            $name,
            ".config.json"
        ))
    };
}

/// Each pinned checkpoint's `config.json` reads as its published geometry;
/// a `-Base` checkpoint's is its chat model's.
#[test]
fn test_qwen3_config_from_str() {
    // vocabulary, width, layers, query heads, key/value heads, head width,
    // feed-forward width.
    let small = Qwen3ContractConfig::new(151_936, 1024, 28, 16, 8, 128, 3072);
    let q1_7b = Qwen3ContractConfig::new(151_936, 2048, 28, 16, 8, 128, 6144);
    let q4b = Qwen3ContractConfig::new(151_936, 2560, 36, 32, 8, 128, 9728);
    let q4b_2507 = q4b.clone().with_rope_theta(5_000_000.0);
    let q8b = Qwen3ContractConfig::new(151_936, 4096, 36, 32, 8, 128, 12288).with_tied_head(false);
    let q30b = Qwen3ContractConfig::new(151_936, 2048, 48, 32, 4, 128, 6144)
        .with_tied_head(false)
        .with_moe(Some(
            Qwen3SparseMoeConfig::new(128, 8, 768).with_norm_top_k(true),
        ));
    let q30b_2507 = q30b.clone().with_rope_theta(10_000_000.0);
    for (name, json, expected) in [
        ("qwen3-0.6b", config_json!("qwen3-0.6b"), small.clone()),
        (
            "qwen3-0.6b-base",
            config_json!("qwen3-0.6b-base"),
            small.clone(),
        ),
        ("qwen3-1.7b", config_json!("qwen3-1.7b"), q1_7b.clone()),
        (
            "qwen3-1.7b-base",
            config_json!("qwen3-1.7b-base"),
            q1_7b.clone(),
        ),
        ("qwen3-4b", config_json!("qwen3-4b"), q4b.clone()),
        ("qwen3-4b-base", config_json!("qwen3-4b-base"), q4b.clone()),
        (
            "qwen3-4b-instruct-2507",
            config_json!("qwen3-4b-instruct-2507"),
            q4b_2507.clone(),
        ),
        (
            "qwen3-4b-thinking-2507",
            config_json!("qwen3-4b-thinking-2507"),
            q4b_2507.clone(),
        ),
        ("qwen3-8b", config_json!("qwen3-8b"), q8b.clone()),
        ("qwen3-8b-base", config_json!("qwen3-8b-base"), q8b.clone()),
        ("qwen3-30b-a3b", config_json!("qwen3-30b-a3b"), q30b.clone()),
        (
            "qwen3-30b-a3b-base",
            config_json!("qwen3-30b-a3b-base"),
            q30b.clone(),
        ),
        (
            "qwen3-30b-a3b-instruct-2507",
            config_json!("qwen3-30b-a3b-instruct-2507"),
            q30b_2507.clone(),
        ),
        (
            "qwen3-30b-a3b-thinking-2507",
            config_json!("qwen3-30b-a3b-thinking-2507"),
            q30b_2507.clone(),
        ),
        (
            "qwen3-coder-30b-a3b-instruct",
            config_json!("qwen3-coder-30b-a3b-instruct"),
            q30b_2507.clone(),
        ),
        (
            "qwen3-4b-saferl",
            config_json!("qwen3-4b-saferl"),
            q4b.clone(),
        ),
        (
            "qwen3guard-gen-0.6b",
            config_json!("qwen3guard-gen-0.6b"),
            small.clone(),
        ),
        (
            "qwen3guard-gen-4b",
            config_json!("qwen3guard-gen-4b"),
            q4b.clone(),
        ),
        (
            "qwen3guard-gen-8b",
            config_json!("qwen3guard-gen-8b"),
            q8b.clone(),
        ),
    ] {
        let config = qwen3_config_from_str(json).unwrap();
        assert_config_eq(name, &config, &expected);
    }
}

/// A model bunsen's Qwen3 is not (Qwen3-Next, a rope scaling bunsen does
/// not read) is `Unsupported`, by the field that says so.
#[test]
fn test_qwen3_config_refuses_other_models() {
    let small = config_json!("qwen3-0.6b");
    for (from, to, field) in [
        (
            "\"model_type\": \"qwen3\"",
            "\"model_type\": \"qwen3_next\"",
            "model_type",
        ),
        (
            "\"rope_scaling\": null",
            "\"rope_scaling\": {\"rope_type\": \"dynamic\", \"factor\": 4.0}",
            "dynamic",
        ),
    ] {
        assert!(small.contains(from), "{from}");
        ErrorMatcher::unsupported()
            .message_contains(field)
            .assert_err(&qwen3_config_from_str(&small.replace(from, to)));
    }
}

/// The model cards' long-context recipe, `YaRN` at a factor of 4 over
/// 32768 positions, as they write it into `config.json`: the rotary of the
/// config, and of its stack, carries it.
#[test]
fn test_qwen3_config_reads_yarn() {
    let small = config_json!("qwen3-0.6b");
    let long = small.replace(
        "\"rope_scaling\": null",
        "\"rope_scaling\": {\"rope_type\": \"yarn\", \"factor\": 4.0, \
         \"original_max_position_embeddings\": 32768}",
    );
    assert_ne!(long, small);
    let config = qwen3_config_from_str(&long).unwrap();
    let yarn = crate::blocks::transformers::embedding::RopeScaling::yarn(4.0, 32768);
    assert_eq!(config.rope_scaling, yarn);
    assert_eq!(config.rotary(8).scaling, yarn);
    assert_eq!(config.dense_stack().rotary.scaling, yarn);
    assert_eq!(
        qwen3_config_from_str(&small).unwrap().rope_scaling,
        crate::blocks::transformers::embedding::RopeScaling::None
    );
}

/// A sliding window in force is `Unsupported`; `use_sliding_window: false`
/// switches a stated one off, as `transformers` reads it.
#[test]
fn test_qwen3_config_refuses_a_window_in_force() {
    let small = config_json!("qwen3-0.6b");
    let windowed = small.replace("\"sliding_window\": null", "\"sliding_window\": 4096");
    assert!(qwen3_config_from_str(&windowed).is_ok(), "switched off");
    ErrorMatcher::unsupported()
        .message_contains("sliding_window")
        .assert_err(&qwen3_config_from_str(&windowed.replace(
            "\"use_sliding_window\": false",
            "\"use_sliding_window\": true",
        )));
}

/// The head is untied where the file says so, or says nothing.
#[test]
fn test_qwen3_config_reads_an_untied_head() {
    let small = config_json!("qwen3-0.6b");
    let untied = small.replace(
        "\"tie_word_embeddings\": true",
        "\"tie_word_embeddings\": false",
    );
    let unsaid = small.replace("\"tie_word_embeddings\": true,", "");
    for json in [untied, unsaid] {
        let config = qwen3_config_from_str(&json).unwrap();
        assert!(!config.tied_head);
        assert_eq!(config.d_model, 1024, "the rest as it was");
    }
}

/// A `qwen3_moe` config reads its experts, `transformers`' defaults for the
/// optional fields (`norm_topk_prob` off, every layer sparse); its expert
/// count under either name; one without it is `InvalidResource`.
#[test]
fn test_qwen3_config_reads_a_moe() {
    let toy = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/testdata/qwen3/toy_moe.config.json"
    ));
    let config = qwen3_config_from_str(toy).unwrap();
    let moe = config.moe.as_ref().unwrap();
    assert_eq!(
        (moe.n_experts, moe.top_k, moe.d_expert, moe.norm_top_k),
        (8, 2, 16, true)
    );
    assert_eq!(
        (moe.sparse_step, moe.dense_layers.as_slice()),
        (1, &[1][..])
    );
    assert_eq!(
        (0..3).map(|i| moe.is_sparse(i)).collect::<Vec<_>>(),
        [true, false, true]
    );
    assert_eq!(config.d_ff, 48);

    let mut json: serde_json::Value = serde_json::from_str(toy).unwrap();
    let fields = json.as_object_mut().unwrap();
    for name in ["norm_topk_prob", "decoder_sparse_step", "mlp_only_layers"] {
        fields.remove(name);
    }
    let bare = qwen3_config_from_str(&json.to_string()).unwrap();
    let moe = bare.moe.unwrap();
    assert!(!moe.norm_top_k && moe.dense_layers.is_empty() && moe.is_sparse(1));
    let fields = json.as_object_mut().unwrap();
    let n = fields.remove("num_local_experts").unwrap();
    ErrorMatcher::invalid_resource()
        .message_contains("num_local_experts")
        .assert_err(&qwen3_config_from_str(&json.to_string()));
    json.as_object_mut()
        .unwrap()
        .insert("num_experts".into(), n);
    assert_eq!(
        qwen3_config_from_str(&json.to_string())
            .unwrap()
            .moe
            .unwrap()
            .n_experts,
        8
    );
}
