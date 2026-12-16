use super::*;
#[cfg(doc)]
use crate::blocks::transformers::decoders::causal::CausalDecoderBlock;
use crate::{
    burner::module::{
        Rekey,
        testing::assert_rekeys,
    },
    errors::testing::{
        ErrorMatcher,
        text,
    },
};

/// The text helper parses and converts; a conversion's error passes
/// through.
#[test]
fn test_config_from_str() {
    let n = config_from_str(r#"{"vocab_size": 7}"#, |t| t.usize("vocab_size")).unwrap();
    assert_eq!(n, 7);
    ErrorMatcher::malformed()
        .display(text::contains("missing_field"))
        .assert_err(&config_from_str(r#"{}"#, |t| t.usize("missing_field")));
}

/// The file helper names the file in a conversion's error, and in a
/// read's.
#[test]
fn test_config_from_path_names_the_file() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let missing = dir.join("no-such-config.json");
    assert!(
        config_from_path(&missing, |t| t.usize("vocab_size"))
            .unwrap_err()
            .to_string()
            .contains("no-such-config.json")
    );
}

/// The Llama line's decoder-layer names (Qwen3's, a Qwen3-MoE's sparse
/// `mlp` among them), onto the block's own; a dense layer's `mlp` passes
/// the sparse mount.
#[test]
fn test_llama_layer_rekey() {
    let rekey = llama_layer_rekey();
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

/// A text stem mounted under a kit's own prefix: the layers, the embedding
/// and the final norm; anything else under the stem as it is.
#[test]
fn test_text_stem_rekey() {
    let rekey = Rekey::drop_rest().mount(
        "language_model.",
        "lm.",
        text_stem_rekey(llama_layer_rekey()),
    );
    assert_rekeys(
        &rekey,
        [
            (
                "language_model.embed_tokens.weight",
                Some("lm.embedding.weight"),
            ),
            (
                "language_model.layers.4.self_attn.q_proj.weight",
                Some("lm.stack.layers.4.attn.c_q.weight"),
            ),
            ("language_model.norm.weight", Some("lm.stack.norm.weight")),
            (
                "language_model.rotary_emb.inv_freq",
                Some("lm.rotary_emb.inv_freq"),
            ),
            ("model.norm.weight", None),
        ],
    );
}
