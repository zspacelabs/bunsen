//! The toy models against `transformers`' own forward.
//!
//! `testdata/qwen3/toy.safetensors` holds a tiny seeded `Qwen3ForCausalLM`'s
//! weights and its answers, computed in float64
//! (`validation/tools/gen_qwen3_toy_fixtures.py`), and an `lm_head.weight` that
//! is not the embedding, which a tied loader must not read.
//! `toy_untied.safetensors` is the same with a head of its own, which the
//! logits are computed through. `toy_moe.safetensors` and
//! `toy_moe_unnormalized.safetensors` are `Qwen3MoeForCausalLM`s
//! (`validation/tools/gen_qwen3_moe_toy_fixtures.py`), their experts stored one
//! tensor per expert. Each geometry comes from its `config.json` through
//! [`qwen3_config_from_path`], and the weights load through
//! the kit's [`TransformersLmKit::load_tensors`], so the loader is under test
//! too.

use burn::prelude::*;
use serial_test::serial;

use super::interop::transformers::qwen3_config_from_path;
use crate::{
    blocks::transformers::models::language_decoder::{
        LmDecoderModel,
        LmKvForwardHidden,
        testing::LmToy,
    },
    burner::module::{
        ModuleInit,
        ToStructureConfig,
    },
    kits::{
        language::generation::qwen3::pretrained::Qwen3ConstructConfig,
        support::pretrained::TransformersLmKit,
    },
    ops::transformers::attention::testing::check_decoder_toy,
    support::testing::{
        BF16_TOY_FRACTION,
        ToyFixture,
        assert_close_to_largest,
        cpu_device,
        guarded_performance_device,
        testdata,
    },
};
/// The toys under `testdata/qwen3/`: a dense one tied and one untied, and
/// the Qwen3 MoE toys (`validation/tools/gen_qwen3_moe_toy_fixtures.py`), the
/// middle of their three layers dense, their experts stored one tensor per
/// expert; `norm_topk_prob` on, tied, and off, untied.
const TOYS: [&str; 4] = ["toy", "toy_untied", "toy_moe", "toy_moe_unnormalized"];

/// A MoE toy's bf16 bound, over its largest logit. In bf16 a token's routing
/// can flip: `transformers`' own bf16 run of each MoE toy flips one token's
/// experts at layer 2 and lands 7.1% (`toy_moe`) and 3.9%
/// (`toy_moe_unnormalized`) off its float64 run, past the dense toys'
/// [`BF16_TOY_FRACTION`].
const BF16_MOE_TOY_FRACTION: f32 = 0.1;

/// The toy `name` under `testdata/qwen3/`, on `device`, its weights loaded.
fn load_toy(
    name: &str,
    device: &Device,
) -> LmToy {
    load_toy_chunked(name, device, None)
}

/// [`load_toy`], its token table in chunks of `chunk_rows` rows when `Some`.
fn load_toy_chunked(
    name: &str,
    device: &Device,
    chunk_rows: Option<usize>,
) -> LmToy {
    let dir = testdata!("qwen3");
    let config = qwen3_config_from_path(&dir.join(format!("{name}.config.json")))
        .expect("read the toy config");
    let mut fixture = ToyFixture::load(dir.join(format!("{name}.safetensors")), device);
    let device = device.clone();
    let mut structure = config.to_structure();
    structure.embedding.chunk_rows = chunk_rows;
    let mut model: LmDecoderModel = structure.init(&device);
    let applied =
        Qwen3ConstructConfig::load_tensors(&config, &mut model, fixture.take_weights(), None)
            .expect("load the toy weights");
    if config.tied_head {
        assert_eq!(applied.unused, ["decoder.head.proj.weight"], "{name}");
    } else {
        assert!(applied.unused.is_empty(), "{name}: {:?}", applied.unused);
        assert!(
            applied
                .applied
                .iter()
                .any(|p| p == "decoder.head.proj.weight")
        );
    }
    LmToy {
        name: name.to_string(),
        model,
        fixture,
        device,
    }
}
/// An uncached pass is `transformers`' forward: the first layer, the
/// normalized hidden states, and the head's logits, tied or its own.
#[test]
#[serial]
fn test_toy_forward() {
    let (device, _memory) = guarded_performance_device();
    for name in TOYS {
        check_forward(&load_toy(name, &device));
    }
}

fn check_forward(toy: &LmToy) {
    let model = &toy.model;
    let embeds = model.embed(toy.ids());
    let seq = embeds.dims()[1];
    let r_emb = model.rotary(seq, &toy.device);

    let layers = &model.decoder.stack.layers;
    let layer0 = layers[0].forward(embeds.clone(), r_emb.for_layer(0), &mut None);
    toy.fixture.assert_io("", "layer0", layer0.clone());
    if toy.fixture.has("layer1") {
        let layer1 = layers[1].forward(layer0, r_emb.for_layer(1), &mut None);
        toy.fixture.assert_io("", "layer1", layer1);
    }
    let hidden = model.forward_hidden(embeds, &r_emb, None);
    toy.fixture.assert_io("", "hidden", hidden.clone());
    toy.fixture.assert_io("", "logits", model.logits(hidden));
}

/// A toy whose token table is in chunks loads from the same checkpoint,
/// and is `transformers`' forward, tied head and untied.
#[test]
#[serial]
fn test_toy_forward_with_a_chunked_table() {
    let (device, _memory) = guarded_performance_device();
    for name in TOYS {
        let whole = load_toy(name, &device);
        let rows = whole.model.embedding.weight.n_rows().div_ceil(3);
        let toy = load_toy_chunked(name, &device, Some(rows));
        assert_eq!(toy.model.embedding.weight.chunk_rows().len(), 3, "{name}");
        check_forward(&toy);
    }
}

/// A prefill and then one step per token, through a cache of every storage
/// that starts too small and grows, is `transformers`' uncached forward.
#[test]
#[serial]
fn test_toy_cached_decode() {
    let (device, _memory) = guarded_performance_device();
    for name in TOYS {
        let toy = load_toy(name, &device);
        check_decoder_toy(&toy, toy.fixture.io("logits"), toy.fixture.io("logits"), 3);
    }
}

/// bf16 parameters on an f32 CPU device, as a `LoadPolicy::as_stored` load
/// places them: the model runs end to end with no mixed op, which burn-flex
/// refuses, so a missed cast fails here; the logits leave it in f32, and
/// land near the f32 toy's (a MoE toy's within [`BF16_MOE_TOY_FRACTION`]).
#[test]
#[serial]
fn test_toy_mixed_dtype() {
    let device = cpu_device();
    for name in TOYS {
        let toy = load_toy(name, &device);
        let fraction = if name.contains("moe") {
            BF16_MOE_TOY_FRACTION
        } else {
            BF16_TOY_FRACTION
        };
        assert_close_to_largest(name, toy.bf16_logits(), toy.fixture.io("logits"), fraction);
    }
}

/// Each toy checked from its header alone, as a checkpoint too large to
/// fetch is: every parameter of the model its loader builds is loaded.
#[test]
#[cfg(feature = "cache")]
fn test_toy_header_check() {
    use crate::kits::{
        language::generation::qwen3::pretrained::Qwen3ConstructConfig,
        support::pretrained::testing::assert_toy_header_checks,
    };

    for name in TOYS {
        assert_toy_header_checks::<Qwen3ConstructConfig>(&testdata!("qwen3"), name);
    }
}
