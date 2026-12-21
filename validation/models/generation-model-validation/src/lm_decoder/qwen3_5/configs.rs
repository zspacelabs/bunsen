//! Each row's checkpoint `config.json`, read, and one model under the hybrid
//! contract.
//!
//! The configs are not committed: each is fetched from the row's repo,
//! pinned, and read through the kit's reader; its contract mapped field by
//! field onto [`HybridLmContractConfig`] lowers to the same structure.

use bunsen::{
    blocks::transformers::models::language_decoder::LmDecoderStructureConfig,
    burner::module::ToStructureConfig,
    data::builds::CONFIG,
    kits::language::generation::{
        hybrid_lm::HybridLmContractConfig,
        qwen3_5::{
            Qwen3_5ContractConfig,
            interop::transformers::qwen3_5_config_from_path,
            pretrained::default_qwen3_5_factory,
        },
    },
    support::testing::assert_config_eq,
};
use validation_support::fetch_subset;

use super::*;

/// Every row's contract, read from its fetched `config.json`, by row id.
fn row_configs() -> Vec<(String, Qwen3_5ContractConfig)> {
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

/// Qwen3.5's contract as the hybrid contract: every field as it is, and
/// none of Olmicro's policy (the write strength unscaled, the gated norm at
/// `rms_eps`, a plain embedding, no peri-norms).
fn hybrid_contract(c: &Qwen3_5ContractConfig) -> HybridLmContractConfig {
    let Qwen3_5ContractConfig {
        n_vocab,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        d_ff,
        linear_key_heads,
        linear_value_heads,
        linear_key_dim,
        linear_value_dim,
        linear_conv_kernel,
        rms_eps,
        rope_theta,
        partial_rotary_factor,
        attn_output_gate,
        layer_kinds,
        full_attention_interval,
        zero_centered_norms,
        rotary_direction,
        qk_norm_placement,
        tied_head,
        softmax_widening,
        logits_dtype,
        moe,
        kv_cache_pre_size,
    } = c;
    HybridLmContractConfig::new(
        *n_vocab,
        *d_model,
        *n_layers,
        *n_heads,
        *n_kv_heads,
        *head_dim,
        *d_ff,
        *linear_key_heads,
        *linear_value_heads,
        *linear_key_dim,
        *linear_value_dim,
    )
    .with_linear_conv_kernel(*linear_conv_kernel)
    .with_beta_scale(1.0)
    .with_linear_norm_eps(None)
    .with_rms_eps(*rms_eps)
    .with_embed_scale(None)
    .with_embed_norm_eps(None)
    .with_rope_theta(*rope_theta)
    .with_partial_rotary_factor(*partial_rotary_factor)
    .with_attn_output_gate(*attn_output_gate)
    .with_layer_kinds(layer_kinds.clone())
    .with_full_attention_interval(*full_attention_interval)
    .with_zero_centered_norms(*zero_centered_norms)
    .with_rotary_direction(*rotary_direction)
    .with_qk_norm_placement(*qk_norm_placement)
    .with_post_norms(false)
    .with_tied_head(*tied_head)
    .with_softmax_widening(*softmax_widening)
    .with_logits_dtype(*logits_dtype)
    .with_moe(moe.clone())
    .with_kv_cache_pre_size(*kv_cache_pre_size)
}

/// The structure `config` lowers to.
fn lowered<C>(config: &C) -> LmDecoderStructureConfig
where
    C: ToStructureConfig,
    C::Structure: ToStructureConfig<Structure = LmDecoderStructureConfig>,
{
    config.to_structure().to_structure()
}

#[test]
fn test_every_rows_config_reads() {
    assert_eq!(row_configs().len(), 13);
}

/// Every row's contract and its mapping onto the hybrid contract lower to
/// the same structure.
#[test]
fn test_every_row_maps_onto_the_hybrid_contract() {
    let rows = row_configs();
    assert_eq!(rows.len(), 13);
    for (id, config) in rows {
        assert_config_eq(&id, &lowered(&hybrid_contract(&config)), &lowered(&config));
    }
}
