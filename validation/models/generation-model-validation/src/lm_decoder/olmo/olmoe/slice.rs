//! The 0924 base, which no card holds whole in float32 (27.7 GB), by its
//! first layers.
//!
//! The kit's config cut to [`SLICE_LAYERS`] layers
//! ([`LmContractMeta::first_layers`]) loads from the whole checkpoint,
//! reading those layers' tensors alone, and its last layer's output is held
//! to `transformers`' hidden states there. The whole model's bf16 decode is
//! `tests/cuda_bf16/lm_decoder/olmo/olmoe.rs`'s.

use bunsen::{
    blocks::transformers::{
        mlp::TransformerFeedForward,
        models::language_decoder::LmContractMeta,
    },
    data::builds::CONFIG,
    kits::{
        language::generation::{
            attention_lm::AttentionLmContractConfig,
            olmo::{
                interop::transformers::olmoe_config_from_path,
                pretrained::{
                    OlmoeConstructConfig,
                    default_olmoe_factory,
                },
            },
        },
        support::pretrained::TransformersLmKit,
    },
    support::testing::{
        DeviceMemoryGuard,
        performance_device,
    },
};

use super::*;

/// `row`'s first layers, loaded from its checkpoint in float32, against
/// `transformers`' over the same ids: their output within [`SLICE_HIDDEN`].
fn check_slice(row: &str) {
    let device = performance_device();
    let _memory = DeviceMemoryGuard::new(&device);
    let record = &transformers_slice_reference()[row];
    let cache = weights_cache();
    let map = default_olmoe_factory()
        .resolve(row, &cache)
        .unwrap()
        .plan(&cache)
        .unwrap();
    let loaded = cache.load(&map).unwrap();
    let config: AttentionLmContractConfig =
        olmoe_config_from_path(loaded.try_path(CONFIG).unwrap())
            .unwrap()
            .first_layers(record.layers);
    let model = OlmoeConstructConfig::load(
        &loaded,
        &config,
        &device,
        LoadPolicy::min_precision(FloatDType::F32),
    )
    .unwrap();
    let layers = &model.decoder.stack.layers;
    assert_eq!(layers.len(), record.layers);
    assert!(
        matches!(layers[0].mlp.branch, TransformerFeedForward::Moe(_)),
        "{row}: a mixture of experts"
    );
    let n = record.prompt_ids.len();
    let ids =
        Tensor::<2, Int>::from_data(TensorData::new(record.prompt_ids.clone(), [1, n]), &device);
    let r_emb = model.rotary(n, &device);
    let mut x = model.embed(ids);
    for (i, layer) in layers.iter().enumerate() {
        x = layer.forward(x, r_emb.for_layer(i), &mut None);
    }
    record.hidden.assert_matches(
        &format!("{row} first {} layers", record.layers),
        x,
        SLICE_HIDDEN,
    );
}

slice_rows!(check_slice);
