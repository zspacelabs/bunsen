//! Every row's checkpoint `config.json`: one geometry, and `OLMoE`'s policy.
//!
//! The configs are not committed: each is fetched from the row's repo at its
//! commit, pinned, and read through the kit's reader into
//! [`AttentionLmContractConfig`]: every `OLMoE` row has one geometry, and
//! reads with `OLMoE`'s policy, which its model then has.

use bunsen::{
    blocks::transformers::{
        attention::csa::QkNormPlacement,
        embedding::RopeScaling,
        mixers::TokenMixerConfig,
        mlp::TransformerFeedForwardConfig,
    },
    burner::module::ToStructureConfig,
    data::builds::CONFIG,
    kits::language::generation::{
        attention_lm::{
            AttentionLmContractConfig,
            interop::transformers::olmoe_config_from_path,
        },
        olmo::pretrained::default_olmoe_factory,
    },
};
use validation_support::fetch_subset;

use super::*;

/// Every row's contract, read from its fetched `config.json`, by row id.
fn row_configs() -> Vec<(String, AttentionLmContractConfig)> {
    let factory = default_olmoe_factory();
    let cache = weights_cache();
    factory
        .ids()
        .into_iter()
        .map(|id| {
            let (_, row) = factory.lookup(&id).unwrap();
            let loaded = fetch_subset(&cache, &row.resource_set(), &[CONFIG]);
            let config = olmoe_config_from_path(loaded.try_path(CONFIG).unwrap())
                .unwrap_or_else(|e| panic!("{id}: {e}"));
            (id, config)
        })
        .collect()
}

/// Every row reads with `OLMoE`'s policy: the QK-norm over each projection's
/// width at the RMS epsilon, its experts in every layer, the rotary embedding
/// unscaled; and its model has it: every layer's attention normalizes each
/// projection, and every layer's feed-forward is the experts.
#[test]
fn test_every_row_reads_olmoes_policy() {
    let rows = row_configs();
    assert_eq!(rows.len(), 6);
    for (id, config) in rows {
        assert_eq!(
            (config.qk_norm, config.qk_norm_eps),
            (Some(QkNormPlacement::Projection), None),
            "{id}"
        );
        assert!(config.moe.is_some(), "{id}: experts");
        assert!(
            (0..config.n_layers).all(|i| config.is_sparse(i)),
            "{id}: every layer sparse"
        );
        assert!(
            matches!(config.rope_scaling, RopeScaling::None),
            "{id}: unscaled"
        );
        let structure = config.to_structure().to_structure();
        let layers = &structure.decoder.stack.layers;
        assert_eq!(layers.len(), config.n_layers, "{id}");
        for (i, layer) in layers.iter().enumerate() {
            match &layer.attn {
                TokenMixerConfig::Attention(attn) => {
                    assert_eq!(attn.qk_norm, QkNormPlacement::Projection, "{id} layer {i}");
                    assert!(attn.norm.is_some(), "{id} layer {i}: a QK-norm");
                }
                other => panic!("{id} layer {i}: attention, not {other:?}"),
            }
            assert!(
                matches!(layer.mlp, TransformerFeedForwardConfig::Moe(_)),
                "{id} layer {i}: experts"
            );
        }
    }
}

#[test]
fn test_every_row_has_one_geometry() {
    let rows = row_configs();
    assert_eq!(rows.len(), 6);
    let mut first: Option<(String, String)> = None;
    for (id, config) in rows {
        let config = format!("{config:?}");
        match &first {
            Some((first_id, geometry)) => {
                assert_eq!(&config, geometry, "{id}: {first_id}'s geometry");
            }
            None => first = Some((id.clone(), config)),
        }
    }
}
