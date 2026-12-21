//! Each row's checkpoint `config.json`, and each validated revision's, and
//! one model under the hybrid contract.
//!
//! The configs are not committed: each is fetched from the row's repo at its
//! commit, pinned (a revision's from the Hub's listing at its branch's
//! commit), and read through the kit's reader; a revision's geometry is its
//! row's, and each contract mapped field by field onto
//! [`HybridLmContractConfig`] lowers to the same structure.

use bunsen::{
    blocks::transformers::{
        attention::csa::QkNormPlacement,
        models::language_decoder::LmDecoderStructureConfig,
    },
    burner::module::ToStructureConfig,
    data::builds::CONFIG,
    kits::language::generation::{
        hybrid_lm::HybridLmContractConfig,
        olmo::{
            OlmicroContractConfig,
            interop::transformers::olmicro_config_from_path,
            pretrained::default_olmicro_factory,
        },
    },
    support::testing::assert_config_eq,
};
use validation_support::fetch_subset;

use super::*;

/// `row`'s contract, from its `config.json`.
fn row_config(row: &str) -> OlmicroContractConfig {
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

/// Olmicro's contract as the hybrid contract: every field as it is; its
/// layer kinds stated; its embedding scale resolved; no rotation (`NoPE`);
/// the attention's default QK-norm placement, after the rotary embedding,
/// which rotates nothing; peri-norms; gains as stored; no experts.
fn hybrid_contract(c: &OlmicroContractConfig) -> HybridLmContractConfig {
    let OlmicroContractConfig {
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
        beta_scale,
        linear_norm_eps,
        rms_eps,
        embed_scale: _,
        embed_norm_eps,
        attn_output_gate,
        layer_kinds: _,
        tied_head,
        softmax_widening,
        logits_dtype,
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
    .with_beta_scale(*beta_scale)
    .with_linear_norm_eps(Some(*linear_norm_eps))
    .with_rms_eps(*rms_eps)
    .with_embed_scale(Some(c.applied_embed_scale()))
    .with_embed_norm_eps(Some(*embed_norm_eps))
    .with_partial_rotary_factor(0.0)
    .with_attn_output_gate(*attn_output_gate)
    .with_layer_kinds(c.kinds())
    .with_zero_centered_norms(false)
    .with_qk_norm_placement(QkNormPlacement::AfterRope)
    .with_post_norms(true)
    .with_tied_head(*tied_head)
    .with_softmax_widening(*softmax_widening)
    .with_logits_dtype(*logits_dtype)
    .with_moe(None)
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

/// Every row's and revision's contract and its mapping onto the hybrid
/// contract lower to the same structure.
#[test]
fn test_every_row_maps_onto_the_hybrid_contract() {
    assert_eq!(ROWS.len(), 15);
    for row in ROWS {
        let config = row_config(row);
        assert_config_eq(row, &lowered(&hybrid_contract(&config)), &lowered(&config));
    }
}
