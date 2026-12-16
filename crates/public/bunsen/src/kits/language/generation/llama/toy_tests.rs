//! The toy models against `transformers`' own forward.
//!
//! `testdata/llama/` holds three tiny seeded `LlamaForCausalLM`s' weights and
//! their answers, computed in float64
//! (`validation/tools/gen_llama_toy_fixtures.py`): `toy`, Llama 2's shape
//! (multi-head, the default rotary, a head of its own); `toy_llama3`, Llama
//! 3.2's (grouped-query, Llama 3.1's NTK-by-parts scaling in all three of its
//! bands, a tied head, and an `lm_head.weight` that is not the embedding, which
//! a tied loader must not read); and `toy_yarn`, the same shape under `YaRN` in
//! all three of its bands, its attention factor scaling the rotary tables, and
//! a head of its own. Each geometry comes from its `config.json` through
//! [`llama_config_from_path`], and the weights load through
//! the kit's [`TransformersLmKit::load_tensors`], so the loader is under test
//! too.

use burn::prelude::*;
use serial_test::serial;

use super::interop::transformers::llama_config_from_path;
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
        language::generation::llama::pretrained::LlamaConstructConfig,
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

/// The toys under `testdata/llama/`.
const TOYS: [&str; 3] = ["toy", "toy_llama3", "toy_yarn"];

/// The toy `name` under `testdata/llama/`, on `device`, its weights loaded,
/// its token table in chunks of `chunk_rows` rows when `Some`.
fn load_toy(
    name: &str,
    device: &Device,
    chunk_rows: Option<usize>,
) -> LmToy {
    let dir = testdata!("llama");
    let config = llama_config_from_path(&dir.join(format!("{name}.config.json")))
        .expect("read the toy config");
    let mut fixture = ToyFixture::load(dir.join(format!("{name}.safetensors")), device);
    let device = device.clone();
    let mut structure = config.to_structure();
    structure.embedding.chunk_rows = chunk_rows;
    let mut model: LmDecoderModel = structure.init(&device);
    let applied =
        LlamaConstructConfig::load_tensors(&config, &mut model, fixture.take_weights(), None)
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
        check_forward(&load_toy(name, &device, None));
    }
}

fn check_forward(toy: &LmToy) {
    let model = &toy.model;
    let embeds = model.embed(toy.ids());
    let r_emb = model.rotary(embeds.dims()[1], &toy.device);
    let layer0 =
        model.decoder.stack.layers[0].forward(embeds.clone(), r_emb.for_layer(0), &mut None);
    toy.fixture.assert_io("", "layer0", layer0);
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
        let rows = load_toy(name, &device, None)
            .model
            .embedding
            .weight
            .n_rows()
            .div_ceil(3);
        let toy = load_toy(name, &device, Some(rows));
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
        let toy = load_toy(name, &device, None);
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
        let toy = load_toy(name, &device, None);
        assert_close_to_largest(
            name,
            toy.bf16_logits(),
            toy.fixture.io("logits"),
            BF16_TOY_FRACTION,
        );
    }
}

/// Each toy checked from its header alone, as a checkpoint too large to
/// fetch is: every parameter of the model its loader builds is loaded.
#[test]
#[cfg(feature = "cache")]
fn test_toy_header_check() {
    use crate::kits::{
        language::generation::llama::pretrained::LlamaConstructConfig,
        support::pretrained::testing::assert_toy_header_checks,
    };

    for name in TOYS {
        assert_toy_header_checks::<LlamaConstructConfig>(&testdata!("llama"), name);
    }
}
