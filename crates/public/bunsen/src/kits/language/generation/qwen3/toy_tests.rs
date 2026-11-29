//! The toy models against `transformers`' own forward.
//!
//! `testdata/qwen3/toy.safetensors` holds a tiny seeded `Qwen3ForCausalLM`'s
//! weights and its answers, computed in float64
//! (`tools/gen_qwen3_toy_fixtures.py`), and an `lm_head.weight` that is not the
//! embedding, which a tied loader must not read. `toy_untied.safetensors` is
//! the same with a head of its own, which the logits are computed through.
//! Each geometry comes from its `config.json` through
//! [`qwen3_config_from_path`], and the weights load through
//! [`load_qwen3_tensors`], so the loader is under test too.

use burn::prelude::*;
use serial_test::serial;

use super::interop::transformers::{
    load_qwen3_tensors,
    qwen3_config_from_path,
};
use crate::{
    blocks::transformers::models::language_decoder::{
        LmDecoderModel,
        LmKvForwardHidden,
        testing::LmToy,
    },
    burner::module::ModuleInit,
    ops::transformers::attention::testing::check_decoder_toy,
    support::testing::{
        BF16_TOY_FRACTION,
        ToyFixture,
        assert_close_to_largest,
        assert_io_close,
        cpu_device,
        guarded_performance_device,
        testdata,
    },
};
/// The tied toy and the untied one: their names under `testdata/qwen3/`.
const TOYS: [&str; 2] = ["toy", "toy_untied"];

/// The toy `name` under `testdata/qwen3/`, on `device`, its weights loaded.
fn load_toy(
    name: &str,
    device: &Device,
) -> LmToy {
    let dir = testdata!("qwen3");
    let config = qwen3_config_from_path(&dir.join(format!("{name}.config.json")))
        .expect("read the toy config");
    let mut fixture = ToyFixture::load(dir.join(format!("{name}.safetensors")), device);
    let device = device.clone();
    let mut model: LmDecoderModel = config.init(&device);
    let applied =
        load_qwen3_tensors(&mut model, fixture.take_weights(), None).expect("load the toy weights");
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

    let layer0 =
        model.decoder.stack.layers[0].forward(embeds.clone(), r_emb.for_layer(0), &mut None);
    assert_io_close("layer 0", layer0, toy.fixture.io("layer0"));
    let hidden = model.forward_hidden(embeds, &r_emb, None);
    assert_io_close("hidden", hidden.clone(), toy.fixture.io("hidden"));
    assert_io_close("logits", model.logits(hidden), toy.fixture.io("logits"));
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
/// land near the f32 toy's.
#[test]
#[serial]
fn test_toy_mixed_dtype() {
    let device = cpu_device();
    for name in TOYS {
        let toy = load_toy(name, &device);
        assert_close_to_largest(
            name,
            toy.bf16_logits(),
            toy.fixture.io("logits"),
            BF16_TOY_FRACTION,
        );
    }
}
