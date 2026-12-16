//! The toy models against `transformers`' own forward.
//!
//! `testdata/qwen3_5/` holds two tiny seeded
//! `Qwen3_5ForConditionalGeneration`s' weights and their answers, computed in
//! float64 (`validation/tools/gen_qwen3_5_toy_fixtures.py`), saved as the
//! published checkpoints are (a `text_config`, a vision tower and `mtp.`
//! tensors beside the text model): `toy` (three linear layers to one full,
//! equal linear key and value heads, a tied head and a decoy `lm_head.weight`)
//! and `toy_untied` (linear and full alternating, twice the value heads, one
//! key/value head, a head of its own), over 72 tokens, past the delta rule's
//! chunk of 64. Each geometry comes from its `config.json` through
//! [`qwen3_5_config_from_path`], and the weights load through
//! the kit's [`TransformersLmKit::load_tensors`], so the reader and the loader
//! are under test too.

use burn::{
    prelude::*,
    tensor::Tolerance,
};
use serial_test::serial;

use super::interop::transformers::qwen3_5_config_from_path;
use crate::{
    blocks::transformers::{
        decoders::stack::DecoderStackMeta,
        models::language_decoder::{
            LmContractMeta,
            LmDecoderModel,
            LmKvForwardHidden,
            testing::LmToy,
        },
    },
    burner::module::ModuleInit,
    kits::{
        language::generation::{
            driver::CachedLm,
            qwen3_5::pretrained::Qwen3_5ConstructConfig,
        },
        support::{
            decoding::{
                CachedStep,
                StackedLm,
            },
            pretrained::TransformersLmKit,
        },
    },
    ops::transformers::attention::{
        KVCacheStorage,
        testing::KV_CACHE_STORAGES,
    },
    support::testing::{
        ToyFixture,
        assert_io_close_within,
        cpu_device,
        guarded_performance_device,
        max_abs_gap,
        testdata,
    },
};

/// The toys' tolerance: relative `1e-3`, absolute `5e-4`. `transformers`
/// runs the norms, the delta rule and the rotary angles in float32 whatever
/// the model's dtype, so the reference is float32's, not float64's, and the
/// toys' 72 positions of random recurrence carry its rounding: the worst
/// value is off by 8.2e-5 on one CPU, 1.03e-4 on another (GitHub's runner),
/// over the shared `1e-4`.
const TOLERANCE: (f32, f32) = (1e-3, 5e-4);

/// [`assert_io_close_within`] the toys' [`TOLERANCE`].
fn close<const D: usize>(
    what: &str,
    actual: Tensor<D>,
    expected: Tensor<D>,
) {
    let (rel, abs) = TOLERANCE;
    assert_io_close_within(what, actual, expected, Tolerance::rel_abs(rel, abs));
}
/// The toys: their names under `testdata/qwen3_5/`; the dense ones, and the
/// Qwen3.5-MoE toys (`validation/tools/gen_qwen3_5_moe_toy_fixtures.py`: the
/// dense toys' geometry, every feed-forward eight experts, two per token,
/// beside a gated shared expert, the experts packed as the published checkpoint
/// stores them).
const TOYS: [&str; 4] = ["toy", "toy_untied", "toy_moe", "toy_moe_untied"];

/// The toy `name` under `testdata/qwen3_5/`, on `device`, its weights loaded.
fn load_toy(
    name: &str,
    device: &Device,
) -> LmToy {
    let dir = testdata!("qwen3_5");
    let config = qwen3_5_config_from_path(&dir.join(format!("{name}.config.json")))
        .expect("read the toy config");
    let mut fixture = ToyFixture::load(dir.join(format!("{name}.safetensors")), device);
    let mut model: LmDecoderModel = config.init(device);
    let applied =
        Qwen3_5ConstructConfig::load_tensors(&config, &mut model, fixture.take_weights(), None)
            .expect("load the toy weights");
    // Unused: the dropped vision tower and prediction head, and a tied
    // toy's decoy head, which a tied model has nowhere to load.
    let dropped = |n: &String| n.starts_with("model.visual.") || n.starts_with("mtp.");
    let rest: Vec<_> = applied.unused.iter().filter(|n| !dropped(n)).collect();
    if config.tied_head {
        assert_eq!(rest, ["decoder.head.proj.weight"], "{name}");
    } else {
        assert!(rest.is_empty(), "{name}: {rest:?}");
    }
    assert!(
        applied
            .unused
            .iter()
            .any(|n| n.starts_with("model.visual."))
            && applied.unused.iter().any(|n| n.starts_with("mtp.")),
        "{name}: the toy carries a vision tower and a prediction head"
    );
    LmToy {
        name: name.to_string(),
        model,
        fixture,
        device: device.clone(),
    }
}

/// The first full-attention layer's index.
fn first_full(toy: &LmToy) -> usize {
    toy.model
        .decoder
        .stack
        .layer_attends()
        .iter()
        .position(|&a| a)
        .expect("a full layer")
}
/// An uncached pass is `transformers`' forward: the first (linear) layer,
/// the first full layer, the normalized hidden states, and the logits.
#[test]
#[serial]
fn test_toy_forward() {
    let (device, _memory) = guarded_performance_device();
    for name in TOYS {
        let toy = load_toy(name, &device);
        let model = &toy.model;
        let embeds = model.embed(toy.ids());
        let r_emb = model.rotary(embeds.dims()[1], &toy.device);
        let full = first_full(&toy);
        let mut x = embeds.clone();
        for (i, layer) in model.decoder.stack.layers.iter().enumerate().take(full + 1) {
            x = layer.forward(x, r_emb.for_layer(i), &mut None);
            if i == 0 {
                close(
                    &format!("{name} layer 0"),
                    x.clone(),
                    toy.fixture.io("layer0"),
                );
            }
        }
        close(
            &format!("{name} full layer {full}"),
            x,
            toy.fixture.io("full0"),
        );
        let hidden = model.forward_hidden(embeds, &r_emb, None);
        close(
            &format!("{name} hidden"),
            hidden.clone(),
            toy.fixture.io("hidden"),
        );
        close(
            &format!("{name} logits"),
            model.logits(hidden),
            toy.fixture.io("logits"),
        );
    }
}

/// A toy's first layers alone ([`first_layers`]) load from its whole
/// checkpoint, and are its forward that far: `toy_moe_untied`'s first two
/// (linear, then full) end at `transformers`' first full layer's output.
///
/// [`first_layers`]: crate::blocks::transformers::models::language_decoder::LmContractMeta::first_layers
#[test]
#[serial]
fn test_a_slice_is_the_forward_that_far() {
    let device = cpu_device();
    let dir = testdata!("qwen3_5");
    let name = "toy_moe_untied";
    let config = qwen3_5_config_from_path(&dir.join(format!("{name}.config.json")))
        .unwrap()
        .first_layers(2);
    let mut fixture = ToyFixture::load(dir.join(format!("{name}.safetensors")), &device);
    let mut model: LmDecoderModel = config.init(&device);
    let applied =
        Qwen3_5ConstructConfig::load_tensors(&config, &mut model, fixture.take_weights(), None)
            .unwrap();
    assert!(applied.unused.iter().any(|n| n.contains("layers.3.")));
    assert_eq!(model.decoder.stack.layers.len(), 2);
    let embeds = model.embed(fixture.ids());
    let r_emb = model.rotary(embeds.dims()[1], &device);
    let mut x = embeds;
    for (i, layer) in model.decoder.stack.layers.iter().enumerate() {
        x = layer.forward(x, r_emb.for_layer(i), &mut None);
    }
    close(&format!("{name} first two layers"), x, fixture.io("full0"));
}

/// A prefill and then one step per token, through a decode state under every
/// KV storage, is `transformers`' uncached forward: each step's logits are
/// the forward's at that position. The prefill runs the delta rule a chunk at
/// a time, the steps one position, and the decode crosses the chunk.
#[test]
#[serial]
fn test_toy_cached_decode() {
    let (device, _memory) = guarded_performance_device();
    for name in TOYS {
        let toy = load_toy(name, &device);
        let expected: Tensor<3> = toy.fixture.io("logits");
        let n = toy.ids().dims()[1];
        let prefill = 3;
        for storage in KV_CACHE_STORAGES {
            check_cached_decode(&toy, &expected, n, prefill, storage);
        }
    }
}

fn check_cached_decode(
    toy: &LmToy,
    expected: &Tensor<3>,
    n: usize,
    prefill: usize,
    storage: KVCacheStorage,
) {
    let model = &toy.model;
    let ids = toy.ids();
    let mut state = model.decode_state(1, n, storage, &toy.device);
    let first = model.prefill(
        model.embed(ids.clone().slice_dim(1, 0..prefill)),
        &mut state,
    );
    let at = |pos: usize| expected.clone().slice_dim(1, pos..=pos).reshape([1, -1]);
    close(&format!("{storage:?} prefill"), first, at(prefill - 1));
    for pos in prefill..n {
        let logits = model.step(ids.clone().slice_dim(1, pos..=pos), &mut state);
        close(&format!("{storage:?} step {pos}"), logits, at(pos));
    }
}

/// How far `transformers`' own forward of each toy in bf16 lands from its
/// float64 logits (the largest absolute difference; `toy`'s logits reach
/// 3.7, `toy_untied`'s 4.0, the MoE toys' 4.0 and 3.8): the toys' random
/// recurrences amplify bf16's rounding, so a fixed share of the logits is no
/// bound.
const TRANSFORMERS_BF16_GAP: [(&str, f32); 4] = [
    ("toy", 1.40),
    ("toy_untied", 0.44),
    ("toy_moe", 1.56),
    ("toy_moe_untied", 1.59),
];

/// bf16 parameters on an f32 CPU device, as a `LoadPolicy::as_stored` load
/// places them: the model runs end to end with no mixed op, which burn-flex
/// refuses, so a missed cast fails here; the logits leave it in f32, and
/// land within twice `transformers`' own bf16 gap of the f32 toy's
/// ([`TRANSFORMERS_BF16_GAP`]).
#[test]
#[serial]
fn test_toy_mixed_dtype() {
    let device = cpu_device();
    for name in TOYS {
        let toy = load_toy(name, &device);
        let gap = max_abs_gap(toy.bf16_logits(), toy.fixture.io("logits"));
        let bound = 2.0
            * TRANSFORMERS_BF16_GAP
                .iter()
                .find(|(toy, _)| *toy == name)
                .expect("a measured gap")
                .1;
        eprintln!("{name}: bf16 logits off by {gap}");
        assert!(
            gap <= bound,
            "{name}: bf16 logits {gap} from f32, over {bound}"
        );
    }
}

/// Each toy checked from its header alone, as a checkpoint too large to
/// fetch is: every parameter of the model its loader builds is loaded.
#[test]
#[cfg(feature = "cache")]
fn test_toy_header_check() {
    use crate::kits::{
        language::generation::qwen3_5::pretrained::Qwen3_5ConstructConfig,
        support::pretrained::testing::assert_toy_header_checks,
    };

    for name in TOYS {
        assert_toy_header_checks::<Qwen3_5ConstructConfig>(&testdata!("qwen3_5"), name);
    }
}
