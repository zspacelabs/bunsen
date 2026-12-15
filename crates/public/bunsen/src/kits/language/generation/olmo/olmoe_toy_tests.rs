//! The `OLMoE` toy models against `transformers`' own forward.
//!
//! `testdata/olmo/` holds two tiny seeded `OlmoeForCausalLM`s' weights and
//! their answers, computed in float64
//! (`validation/tools/gen_olmoe_toy_fixtures.py`), saved as the published
//! checkpoints are, their experts one tensor per expert: `olmoe_toy` (equal
//! query and key/value heads, `norm_topk_prob` off, a head of its own) and
//! `olmoe_toy_gqa` (four query heads to two key/value heads, so the QK-norms'
//! widths differ, `norm_topk_prob` on, a tied head beside a stray
//! `lm_head.weight`). Each geometry comes from its `config.json` through
//! [`olmoe_config_from_path`], and the weights load
//! through the kit's [`TransformersLmKit::load_tensors`], so the reader and the
//! loader (its expert stacking) are under test too.

use burn::prelude::*;
use serial_test::serial;

use super::interop::transformers::olmoe_config_from_path;
use crate::{
    blocks::transformers::models::language_decoder::{
        LmDecoderModel,
        LmKvForwardHidden,
        testing::LmToy,
    },
    burner::module::ModuleInit,
    kits::{
        language::generation::olmo::pretrained::OlmoeConstructConfig,
        support::pretrained::TransformersLmKit,
    },
    ops::transformers::attention::testing::check_decoder_toy,
    support::testing::{
        ToyFixture,
        assert_close_to_largest,
        cpu_device,
        guarded_performance_device,
        testdata,
    },
};

/// The toys under `testdata/olmo/`.
const TOYS: [&str; 2] = ["olmoe_toy", "olmoe_toy_gqa"];

/// A toy's bf16 bound, over its largest logit, as the Qwen3 MoE toys'.
///
/// The toys' router logits are far enough apart that bf16 routes as float64
/// does (`validation/tools/gen_olmoe_toy_fixtures.py`'s `MIN_LOGIT_GAP`), so
/// the gap is rounding alone, and rounding order moves it: `transformers`' own
/// bf16 run lands 1.3% (`olmoe_toy`) and 2.2% (`olmoe_toy_gqa`) off its float64
/// one, and 4.6% on `olmoe_toy_gqa` with only its norms' gain applied in f32;
/// bunsen's lands 5.5% on `olmoe_toy_gqa`, past a dense toy's 5%.
const BF16_MOE_TOY_FRACTION: f32 = 0.1;

/// The toy `name` under `testdata/olmo/`, on `device`, its weights loaded:
/// every parameter, and of the checkpoint only a tied toy's stray
/// `lm_head.weight` unused.
fn load_toy(
    name: &str,
    device: &Device,
) -> LmToy {
    let dir = testdata!("olmo");
    let config = olmoe_config_from_path(&dir.join(format!("{name}.config.json")))
        .expect("read the toy config");
    let mut fixture = ToyFixture::load(dir.join(format!("{name}.safetensors")), device);
    let mut model: LmDecoderModel = config.init(device);
    let applied =
        OlmoeConstructConfig::load_tensors(&config, &mut model, fixture.take_weights(), None)
            .expect("load the toy weights");
    if config.tied_head {
        assert_eq!(applied.unused, ["decoder.head.proj.weight"], "{name}");
    } else {
        assert!(applied.unused.is_empty(), "{name}: {:?}", applied.unused);
    }
    LmToy {
        name: name.to_string(),
        model,
        fixture,
        device: device.clone(),
    }
}

/// An uncached pass is `transformers`' forward: the first two layers, the
/// first layer's experts, the normalized hidden states, and the logits.
#[test]
#[serial]
fn test_toy_forward() {
    let (device, _memory) = guarded_performance_device();
    for name in TOYS {
        let toy = load_toy(name, &device);
        let model = &toy.model;
        let embeds = model.embed(toy.ids());
        let r_emb = model.rotary(embeds.dims()[1], &toy.device);
        let layers = &model.decoder.stack.layers;
        toy.fixture.assert_io(
            "",
            "moe0",
            layers[0].mlp.branch.forward(toy.fixture.io("moe0_in")),
        );
        let layer0 = layers[0].forward(embeds.clone(), r_emb.for_layer(0), &mut None);
        toy.fixture.assert_io("", "layer0", layer0.clone());
        let layer1 = layers[1].forward(layer0, r_emb.for_layer(1), &mut None);
        toy.fixture.assert_io("", "layer1", layer1);
        let hidden = model.forward_hidden(embeds, &r_emb, None);
        toy.fixture.assert_io("", "hidden", hidden.clone());
        toy.fixture.assert_io("", "logits", model.logits(hidden));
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
/// places them: the model runs end to end with no mixed op, and its f32
/// logits land within [`BF16_MOE_TOY_FRACTION`] of the f32 toy's.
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
            BF16_MOE_TOY_FRACTION,
        );
    }
}

/// Each toy checked from its header alone, as a checkpoint too large to
/// fetch is: every parameter of the model its loader builds is loaded.
#[test]
#[cfg(feature = "cache")]
fn test_toy_header_check() {
    use crate::kits::{
        language::generation::olmo::pretrained::OlmoeConstructConfig,
        support::pretrained::testing::assert_toy_header_checks,
    };

    for name in TOYS {
        assert_toy_header_checks::<OlmoeConstructConfig>(&testdata!("olmo"), name);
    }
}
