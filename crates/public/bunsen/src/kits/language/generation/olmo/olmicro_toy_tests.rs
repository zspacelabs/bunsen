//! The Olmicro toy models against `transformers`' own forward.
//!
//! `testdata/olmo/` holds two tiny seeded `OlmicroForCausalLM`s' weights and
//! their answers, computed in float64 by the checkpoints' remote code
//! (`validation/tools/gen_olmicro_toy_fixtures.py`), saved as the published
//! checkpoints are: `olmicro_toy` (equal attention heads, the default 4:1
//! pattern over ten layers, β · 2) and `olmicro_toy_gqa` (four query heads to
//! two key/value heads, twice the linear value heads, an irregular pattern,
//! β unscaled), over 72 tokens, past the delta rule's chunk of 64. Each
//! geometry comes from its `config.json` through [`olmicro_config_from_path`],
//! and the weights load through the kit's [`TransformersLmKit::load_tensors`],
//! so the reader and the loader (its joins among them) are under test too.

use burn::{
    prelude::*,
    tensor::Tolerance,
};
use serial_test::serial;

use super::interop::transformers::olmicro_config_from_path;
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
            olmo::pretrained::OlmicroConstructConfig,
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

/// The toys' tolerance: relative `1e-3`, absolute `5e-4`, Qwen3.5's toys'.
/// `transformers` runs the norms and the delta rule in float32 whatever the
/// model's dtype, so the reference is float32's, not float64's, and the
/// toys' 72 positions of random recurrence carry its rounding.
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

/// The toys: their names under `testdata/olmo/`.
const TOYS: [&str; 2] = ["olmicro_toy", "olmicro_toy_gqa"];

/// The toy `name` under `testdata/olmo/`, on `device`, its weights loaded;
/// every tensor used.
fn load_toy(
    name: &str,
    device: &Device,
) -> LmToy {
    let dir = testdata!("olmo");
    let config = olmicro_config_from_path(&dir.join(format!("{name}.config.json")))
        .expect("read the toy config");
    let mut fixture = ToyFixture::load(dir.join(format!("{name}.safetensors")), device);
    let mut model: LmDecoderModel = config.init(device);
    let applied =
        OlmicroConstructConfig::load_tensors(&config, &mut model, fixture.take_weights(), None)
            .expect("load the toy weights");
    assert!(applied.unused.is_empty(), "{name}: {:?}", applied.unused);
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

/// An uncached pass is `transformers`' forward: the embedding (scaled, then
/// normalized), the first (linear) layer, the first full layer, the
/// normalized hidden states, and the logits.
#[test]
#[serial]
fn test_toy_forward() {
    let (device, _memory) = guarded_performance_device();
    for name in TOYS {
        let toy = load_toy(name, &device);
        let model = &toy.model;
        let embeds = model.embed(toy.ids());
        close(
            &format!("{name} embedding"),
            embeds.clone(),
            toy.fixture.io("embed"),
        );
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
/// checkpoint, and are its forward that far: `olmicro_toy_gqa`'s first two
/// (linear, then full) end at `transformers`' first full layer's output.
///
/// [`first_layers`]: crate::blocks::transformers::models::language_decoder::LmContractMeta::first_layers
#[test]
#[serial]
fn test_a_slice_is_the_forward_that_far() {
    let device = cpu_device();
    let dir = testdata!("olmo");
    let name = "olmicro_toy_gqa";
    let config = olmicro_config_from_path(&dir.join(format!("{name}.config.json")))
        .unwrap()
        .first_layers(2);
    let mut fixture = ToyFixture::load(dir.join(format!("{name}.safetensors")), &device);
    let mut model: LmDecoderModel = config.init(&device);
    let applied =
        OlmicroConstructConfig::load_tensors(&config, &mut model, fixture.take_weights(), None)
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
/// a time, the steps one position, and the decode crosses the chunk; the
/// attention layers, without positions, see only the cache.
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
    let name = &toy.name;
    close(
        &format!("{name} {storage:?} prefill"),
        first,
        at(prefill - 1),
    );
    for pos in prefill..n {
        let logits = model.step(ids.clone().slice_dim(1, pos..=pos), &mut state);
        close(&format!("{name} {storage:?} step {pos}"), logits, at(pos));
    }
}

/// How far `transformers`' own forward of each toy in bf16 lands from its
/// float64 logits (the largest absolute difference; the logits reach 3.7
/// and 3.8), as the generator prints it: the toys' random recurrences
/// amplify bf16's rounding, so a fixed share of the logits is no bound.
const TRANSFORMERS_BF16_GAP: [(&str, f32); 2] =
    [("olmicro_toy", 2.843), ("olmicro_toy_gqa", 1.937)];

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
        language::generation::olmo::pretrained::OlmicroConstructConfig,
        support::pretrained::testing::assert_toy_header_checks,
    };

    for name in TOYS {
        assert_toy_header_checks::<OlmicroConstructConfig>(&testdata!("olmo"), name);
    }
}
