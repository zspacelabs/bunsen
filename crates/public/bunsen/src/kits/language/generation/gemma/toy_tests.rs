//! The toy models against `transformers`' own forward.
//!
//! `testdata/gemma/` holds four tiny seeded Gemmas' weights and their
//! answers, computed in float64 (`validation/tools/gen_gemma_toy_fixtures.py`):
//! two Gemma 3s (grouped-query and multi-query), a Gemma 2 and a Gemma 1, each
//! with the features of its generation set to bind (a window of 4 against 16
//! tokens, a `query_pre_attn_scalar` that is not the head width, a linear
//! factor on the global table alone, caps of 2 and 3, random norm weights).
//! Each geometry comes from its `config.json` through
//! [`gemma_config_from_path`], and the weights load through
//! the kit's [`TransformersLmKit::load_tensors`], so the reader and the loader
//! are under test too.

use burn::prelude::*;
use serial_test::serial;

use super::interop::transformers::gemma_config_from_path;
use crate::{
    blocks::transformers::models::language_decoder::{
        LmDecoderModel,
        LmKvForwardHidden,
        testing::LmToy,
    },
    burner::module::ModuleInit,
    kits::{
        language::generation::gemma::pretrained::GemmaConstructConfig,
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
/// The toys: their names under `testdata/gemma/`.
const TOYS: [&str; 4] = ["gemma3_toy", "gemma3_toy_mqa", "gemma2_toy", "gemma_toy"];

/// The toy `name` under `testdata/gemma/`, on `device`, its weights loaded.
fn load_toy(
    name: &str,
    device: &Device,
) -> LmToy {
    let dir = testdata!("gemma");
    let config = gemma_config_from_path(&dir.join(format!("{name}.config.json")))
        .expect("read the toy config");
    let mut fixture = ToyFixture::load(dir.join(format!("{name}.safetensors")), device);
    let mut model: LmDecoderModel = config.init(device);
    let applied =
        GemmaConstructConfig::load_tensors(&config, &mut model, fixture.take_weights(), None)
            .expect("load the toy weights");
    assert!(applied.unused.is_empty(), "{name}: {:?}", applied.unused);
    LmToy {
        name: name.to_string(),
        model,
        fixture,
        device: device.clone(),
    }
}
/// An uncached pass is `transformers`' forward: the first layer, the
/// normalized hidden states, and the logits.
#[test]
#[serial]
fn test_toy_forward() {
    let (device, _memory) = guarded_performance_device();
    for name in TOYS {
        let toy = load_toy(name, &device);
        let model = &toy.model;
        let embeds = model.embed(toy.ids());
        let r_emb = model.rotary(embeds.dims()[1], &toy.device);
        let layer0 =
            model.decoder.stack.layers[0].forward(embeds.clone(), r_emb.for_layer(0), &mut None);
        toy.fixture.assert_io(name, "layer0", layer0);
        let hidden = model.forward_hidden(embeds, &r_emb, None);
        toy.fixture.assert_io(name, "hidden", hidden.clone());
        toy.fixture.assert_io(name, "logits", model.logits(hidden));
    }
}

/// A prefill and then one step per token, through a cache of every storage
/// that starts too small and grows, is `transformers`' uncached forward:
/// past the window, the sliding layers' caches keep only it.
#[test]
#[serial]
fn test_toy_cached_decode() {
    let (device, _memory) = guarded_performance_device();
    for name in TOYS {
        let toy = load_toy(name, &device);
        let logits: Tensor<3> = toy.fixture.io("logits");
        check_decoder_toy(&toy, logits.clone(), logits, 3);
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

/// Each toy checked from its header alone, as a checkpoint too large to
/// fetch is: every parameter of the model its loader builds is loaded.
#[test]
#[cfg(feature = "cache")]
fn test_toy_header_check() {
    use crate::kits::{
        language::generation::gemma::pretrained::GemmaConstructConfig,
        support::pretrained::testing::assert_toy_header_checks,
    };

    for name in TOYS {
        assert_toy_header_checks::<GemmaConstructConfig>(&testdata!("gemma"), name);
    }
}
