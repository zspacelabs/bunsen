//! Each row's checkpoint `config.json`, and each validated revision's, read
//! with Olmicro's policy.
//!
//! The configs are not committed: each is fetched from the row's repo at its
//! commit, pinned (a revision's from the Hub's listing at its branch's
//! commit), and read through the kit's reader into
//! [`HybridLmContractConfig`]: a revision's geometry is its row's, and every
//! row and revision reads with Olmicro's policy, which its model then has.

use bunsen::{
    blocks::{
        norm::BunsenNormalizationConfig,
        transformers::{
            attention::csa::{
                AttentionOutputGate,
                QkNormPlacement,
            },
            embedding::EmbeddingScaleOrder,
            mixers::{
                HybridMixerKind,
                TokenMixerConfig,
            },
            mlp::TransformerFeedForwardConfig,
        },
    },
    burner::module::ToStructureConfig,
    data::builds::CONFIG,
    kits::language::generation::{
        hybrid_lm::HybridLmContractConfig,
        olmo::{
            interop::transformers::olmicro_config_from_path,
            pretrained::default_olmicro_factory,
        },
    },
};
use validation_support::fetch_subset;

use super::*;

/// `row`'s contract, from its `config.json`.
fn row_config(row: &str) -> HybridLmContractConfig {
    let factory = default_olmicro_factory();
    let cache = weights_cache();
    let resolved = factory
        .resolve(row, &cache)
        .unwrap_or_else(|e| panic!("{row}: {e}"));
    let set = resolved.model.to_resource_set();
    let loaded = fetch_subset(&cache, &set, &[CONFIG]);
    olmicro_config_from_path(loaded.try_path(CONFIG).unwrap())
        .unwrap_or_else(|e| panic!("{row}: {e}"))
}

/// `row`'s geometry, from its `config.json`.
fn geometry(row: &str) -> String {
    format!("{:?}", row_config(row))
}

/// An RMS norm config's epsilon.
fn rms_eps(
    what: &str,
    norm: &BunsenNormalizationConfig,
) -> f64 {
    match norm {
        BunsenNormalizationConfig::Rms(rms) => rms.epsilon,
        other => panic!("{what}: an RMS norm, not {other:?}"),
    }
}

#[test]
fn test_every_revision_is_its_rows_geometry() {
    let factory = default_olmicro_factory();
    assert_eq!(factory.ids().len(), 5);
    for row in ROWS {
        let config = geometry(row);
        if let Some((base, _)) = row.split_once('@') {
            assert_eq!(config, geometry(base), "{row}: its row's geometry");
        }
    }
}

/// Every row and revision reads with Olmicro's policy: its layer kinds
/// stated, the projected gate per output channel, no positions (`NoPE`)
/// with the QK-norm after the rotary embedding, which rotates nothing, the
/// write strength doubled and the gated norm at 1e-5, the embedding scaled
/// by `√d_model` and then normalized, peri-norms, gains as stored, no
/// experts; and its model has it, layer by layer.
#[test]
fn test_every_row_reads_olmicros_policy() {
    assert_eq!(ROWS.len(), 15);
    for row in ROWS {
        let config = row_config(row);
        assert_eq!(config.layer_kinds.len(), config.n_layers, "{row}: kinds");
        assert!(
            config.layer_kinds.contains(&HybridMixerKind::Full),
            "{row}: a full layer"
        );
        assert_eq!(
            config.attn_output_gate,
            Some(AttentionOutputGate::ElementwiseProjected),
            "{row}"
        );
        assert_eq!(config.partial_rotary_factor, 0.0, "{row}: NoPE");
        assert_eq!(config.rotary_dim(), 0, "{row}: NoPE");
        assert_eq!(
            config.qk_norm_placement,
            QkNormPlacement::AfterRope,
            "{row}"
        );
        assert!(!config.zero_centered_norms, "{row}: gains as stored");
        assert_eq!(config.beta_scale, 2.0, "{row}");
        assert_eq!(config.linear_norm_eps, Some(1e-5), "{row}");
        let scale = config.embed_scale.expect("an embedding scale");
        let root = (config.d_model as f64).sqrt();
        assert!(
            (scale - root).abs() <= 1e-12 * root,
            "{row}: the embedding scale {scale}, √d_model {root}"
        );
        assert_eq!(config.embed_norm_eps, Some(1e-6), "{row}");
        assert!(config.post_norms, "{row}: peri-norms");
        assert!(config.moe.is_none(), "{row}: no experts");

        let structure = config.to_structure().to_structure();
        let embedding = &structure.embedding;
        assert_eq!(embedding.scale, Some(scale), "{row}");
        assert_eq!(
            embedding.scale_order,
            EmbeddingScaleOrder::BeforeNorm,
            "{row}"
        );
        let norm = embedding.norm.as_ref().expect("an embedding norm");
        assert_eq!(rms_eps(row, norm), 1e-6, "{row}: embed_norm_eps");
        assert_eq!(
            structure.decoder.stack.rotary.rotary_dim,
            Some(0),
            "{row}: a rotary table that rotates nothing"
        );
        let layers = &structure.decoder.stack.layers;
        assert_eq!(layers.len(), config.n_layers, "{row}");
        for (i, (layer, kind)) in layers.iter().zip(&config.layer_kinds).enumerate() {
            assert!(layer.post_norms, "{row} layer {i}: peri-norms");
            match (kind, &layer.attn) {
                (HybridMixerKind::Full, TokenMixerConfig::Attention(attn)) => {
                    assert_eq!(attn.qk_norm, QkNormPlacement::AfterRope, "{row} layer {i}");
                    assert!(attn.norm.is_some(), "{row} layer {i}: a QK-norm");
                    assert_eq!(
                        attn.output_gate,
                        Some(AttentionOutputGate::ElementwiseProjected),
                        "{row} layer {i}"
                    );
                }
                (HybridMixerKind::Linear, TokenMixerConfig::GatedDeltaNet(net)) => {
                    assert_eq!(net.beta_scale, 2.0, "{row} layer {i}");
                    assert_eq!(
                        rms_eps(row, &net.norm.norm),
                        1e-5,
                        "{row} layer {i}: linear_norm_eps"
                    );
                }
                (kind, other) => panic!("{row} layer {i}: a {kind:?} layer, not {other:?}"),
            }
            assert!(
                !matches!(layer.mlp, TransformerFeedForwardConfig::Moe(_)),
                "{row} layer {i}: a SwiGLU"
            );
        }
    }
}
