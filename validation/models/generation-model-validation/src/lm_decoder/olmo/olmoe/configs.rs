//! Every row's checkpoint `config.json`: one geometry, and one model under
//! the attention contract.
//!
//! The configs are not committed: each is fetched from the row's repo at its
//! commit, pinned, and read through the kit's reader: every `OLMoE` row has
//! one geometry, and its contract mapped field by field onto
//! [`AttentionLmContractConfig`] lowers to the same structure.

use bunsen::{
    blocks::transformers::{
        embedding::RopeScaling,
        mixers::TokenMixerConfig,
        models::language_decoder::LmDecoderStructureConfig,
    },
    burner::module::ToStructureConfig,
    data::builds::CONFIG,
    kits::language::generation::{
        attention_lm::AttentionLmContractConfig,
        olmo::{
            OlmoeContractConfig,
            interop::transformers::olmoe_config_from_path,
            pretrained::default_olmoe_factory,
        },
    },
    support::testing::assert_config_eq,
};
use validation_support::fetch_subset;

use super::*;

/// Every row's contract, read from its fetched `config.json`, by row id.
fn row_configs() -> Vec<(String, OlmoeContractConfig)> {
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

/// `OLMoE`'s contract as the attention contract: every field as it is, its
/// QK-norm placement always on at its `rms_eps`, its experts in every layer
/// (a step of 1, no dense layers), unscaled.
fn attention_contract(c: &OlmoeContractConfig) -> AttentionLmContractConfig {
    let OlmoeContractConfig {
        n_vocab,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        d_ff,
        moe,
        rms_eps,
        rope_theta,
        rotary_direction,
        qk_norm_placement,
        tied_head,
        softmax_widening,
        logits_dtype,
        kv_cache_pre_size,
    } = c;
    AttentionLmContractConfig::new(
        *n_vocab,
        *d_model,
        *n_layers,
        *n_heads,
        *n_kv_heads,
        *head_dim,
        *d_ff,
    )
    .with_rms_eps(*rms_eps)
    .with_rope_theta(*rope_theta)
    .with_rope_scaling(RopeScaling::None)
    .with_tied_head(*tied_head)
    .with_qk_norm(Some(*qk_norm_placement))
    .with_qk_norm_eps(None)
    .with_moe(moe.clone())
    .with_sparse_step(1)
    .with_dense_layers(Vec::new())
    .with_softmax_widening(*softmax_widening)
    .with_logits_dtype(*logits_dtype)
    .with_rotary_direction(*rotary_direction)
    .with_kv_cache_pre_size(*kv_cache_pre_size)
}

/// The structure `config` lowers to, every QK-norm config at burn's lazy
/// width: the attention sizes its QK-norms to their placement's width,
/// whatever the config says.
fn lowered<C>(config: &C) -> LmDecoderStructureConfig
where
    C: ToStructureConfig,
    C::Structure: ToStructureConfig<Structure = LmDecoderStructureConfig>,
{
    let mut structure = config.to_structure().to_structure();
    for layer in &mut structure.decoder.stack.layers {
        if let TokenMixerConfig::Attention(attn) = &mut layer.attn {
            attn.norm = attn.norm.take().map(|norm| norm.with_num_features(0));
        }
    }
    structure
}

/// Every row's contract and its mapping onto the attention contract lower
/// to the same structure, but the QK-norm configs' widths.
#[test]
fn test_every_row_maps_onto_the_attention_contract() {
    let rows = row_configs();
    assert_eq!(rows.len(), 6);
    for (id, config) in rows {
        assert_config_eq(
            &id,
            &lowered(&attention_contract(&config)),
            &lowered(&config),
        );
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
