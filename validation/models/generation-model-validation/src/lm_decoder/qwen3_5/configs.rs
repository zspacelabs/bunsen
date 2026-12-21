//! Every row's checkpoint `config.json`, read with Qwen3.5's policy.
//!
//! The configs are not committed: each is fetched from the row's repo,
//! pinned, and read through the kit's reader into
//! [`HybridLmContractConfig`]: every row reads with Qwen3.5's policy, which
//! its model then has.

use bunsen::{
    blocks::{
        norm::BunsenNormalizationConfig,
        transformers::{
            attention::csa::{
                AttentionOutputGate,
                QkNormPlacement,
            },
            embedding::RotaryDirection,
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
        qwen3_5::{
            interop::transformers::qwen3_5_config_from_path,
            pretrained::default_qwen3_5_factory,
        },
    },
};
use validation_support::fetch_subset;

use super::*;

/// Every row's contract, read from its fetched `config.json`, by row id.
fn row_configs() -> Vec<(String, HybridLmContractConfig)> {
    let factory = default_qwen3_5_factory();
    let cache = weights_cache();
    factory
        .ids()
        .into_iter()
        .map(|id| {
            let (_, row) = factory.lookup(&id).unwrap();
            let loaded = fetch_subset(&cache, &row.resource_set(), &[CONFIG]);
            let config = qwen3_5_config_from_path(loaded.try_path(CONFIG).unwrap())
                .unwrap_or_else(|e| panic!("{id}: {e}"));
            (id, config)
        })
        .collect()
}

#[test]
fn test_every_rows_config_reads() {
    assert_eq!(row_configs().len(), 13);
}

/// Every row reads with Qwen3.5's policy: its layer kinds stated, a gate
/// per output value, the QK-norm before a rotary embedding over a share of
/// each head, `1 + w` norms, and none of Olmicro's (a plain embedding, the
/// write strength unscaled, the gated norm at the RMS epsilon, no
/// peri-norms); and its model has it, layer by layer, its feed-forward the
/// experts exactly when the row has them.
#[test]
fn test_every_row_reads_qwen3_5s_policy() {
    let rows = row_configs();
    assert_eq!(rows.len(), 13);
    for (id, config) in rows {
        assert_eq!(config.layer_kinds.len(), config.n_layers, "{id}: kinds");
        assert_eq!(
            config.attn_output_gate,
            Some(AttentionOutputGate::Elementwise),
            "{id}"
        );
        assert_eq!(
            config.qk_norm_placement,
            QkNormPlacement::BeforeRope,
            "{id}"
        );
        assert_eq!(config.rotary_direction, RotaryDirection::Forward, "{id}");
        assert!(config.rotary_dim() > 0, "{id}: rotated");
        assert!(config.zero_centered_norms, "{id}: `1 + w` norms");
        assert_eq!(config.beta_scale, 1.0, "{id}");
        assert_eq!(
            (
                config.linear_norm_eps,
                config.embed_scale,
                config.embed_norm_eps
            ),
            (None, None, None),
            "{id}"
        );
        assert!(!config.post_norms, "{id}: no peri-norms");

        let structure = config.to_structure().to_structure();
        let embedding = &structure.embedding;
        assert!(
            embedding.scale.is_none() && embedding.norm.is_none(),
            "{id}: a plain embedding"
        );
        assert_eq!(
            structure.decoder.stack.rotary.rotary_dim,
            Some(config.rotary_dim()),
            "{id}"
        );
        let layers = &structure.decoder.stack.layers;
        assert_eq!(layers.len(), config.n_layers, "{id}");
        for (i, (layer, kind)) in layers.iter().zip(&config.layer_kinds).enumerate() {
            assert!(!layer.post_norms, "{id} layer {i}: no peri-norms");
            match (kind, &layer.attn) {
                (HybridMixerKind::Full, TokenMixerConfig::Attention(attn)) => {
                    assert_eq!(attn.qk_norm, QkNormPlacement::BeforeRope, "{id} layer {i}");
                    assert!(attn.norm.is_some(), "{id} layer {i}: a QK-norm");
                    assert_eq!(
                        attn.output_gate,
                        Some(AttentionOutputGate::Elementwise),
                        "{id} layer {i}"
                    );
                }
                (HybridMixerKind::Linear, TokenMixerConfig::GatedDeltaNet(net)) => {
                    assert_eq!(net.beta_scale, 1.0, "{id} layer {i}");
                    match &net.norm.norm {
                        BunsenNormalizationConfig::Rms(rms) => {
                            assert_eq!(rms.epsilon, config.rms_eps, "{id} layer {i}")
                        }
                        other => panic!("{id} layer {i}: an RMS gated norm, not {other:?}"),
                    }
                }
                (kind, other) => panic!("{id} layer {i}: a {kind:?} layer, not {other:?}"),
            }
            assert_eq!(
                matches!(layer.mlp, TransformerFeedForwardConfig::Moe(_)),
                config.moe.is_some(),
                "{id} layer {i}: experts as the row has them"
            );
        }
    }
}
