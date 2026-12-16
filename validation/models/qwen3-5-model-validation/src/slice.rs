//! The mixtures of experts no device holds whole, by their first layers.
//!
//! [`SLICE_ROWS`]' checkpoints (72 GB in bf16 for `Qwen3.5-35B-A3B`) fit no
//! 24 GB device, but their first layers do: the kit's config cut to them
//! ([`LmContractMeta::first_layers`]) loads from the whole
//! checkpoint, reading those layers' tensors alone, and its last layer's
//! output is held to `transformers`' run of the same cut. In float32 on
//! wgpu, one layer's packed `gate_up_proj` is 2 GiB, past one buffer, so the
//! experts run in groups.

use bunsen::{
    blocks::transformers::{
        mlp::TransformerFeedForward,
        models::language_decoder::LmContractMeta,
    },
    burner::device::max_buffer_bytes,
    data::builds::CONFIG,
    kits::{
        language::generation::qwen3_5::{
            Qwen3_5ContractConfig,
            interop::transformers::qwen3_5_config_from_path,
            pretrained::{
                Qwen3_5ConstructConfig,
                default_qwen3_5_factory,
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
/// On a device with a buffer cap, the experts are in groups.
fn check_slice(row: &str) {
    let device = performance_device();
    let _memory = DeviceMemoryGuard::new(&device);
    let record = &transformers_slice_reference()[row];
    let cache = weights_cache();
    let map = default_qwen3_5_factory()
        .unwrap()
        .resolve(row, &cache)
        .unwrap()
        .plan(&cache)
        .unwrap();
    let loaded = cache.load(&map).unwrap();
    let config: Qwen3_5ContractConfig = qwen3_5_config_from_path(loaded.try_path(CONFIG).unwrap())
        .unwrap()
        .first_layers(record.layers);
    let model = Qwen3_5ConstructConfig::load(
        &loaded,
        &config,
        &device,
        LoadPolicy::min_precision(FloatDType::F32),
    )
    .unwrap();
    let layers = &model.decoder.stack.layers;
    assert_eq!(layers.len(), record.layers);
    let TransformerFeedForward::Moe(moe) = &layers[0].mlp.branch else {
        panic!("{row}: a mixture of experts");
    };
    let groups = moe.experts.gate_up_proj.chunk_rows();
    eprintln!("{row}: experts in groups of {groups:?}");
    if max_buffer_bytes(&device).is_some() {
        assert!(groups.len() > 1, "{row}: experts past a buffer, whole");
    }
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

#[test]
#[serial_test::serial]
fn qwen3_5_35b_a3b() {
    check_slice("qwen3.5-35b-a3b");
}
