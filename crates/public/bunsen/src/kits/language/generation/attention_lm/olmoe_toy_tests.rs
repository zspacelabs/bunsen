//! The `OLMoE` toy models against `transformers`' own forward.
//!
//! `testdata/olmo/` holds two tiny seeded `OlmoeForCausalLM`s' weights and
//! their answers, computed in float64
//! (`validation/tools/gen_olmoe_toy_fixtures.py`), saved as the published
//! checkpoints are, their experts one tensor per expert: `olmoe_toy` (equal
//! query and key/value heads, `norm_topk_prob` off, a head of its own) and
//! `olmoe_toy_gqa` (four query heads to two key/value heads, so the QK-norms'
//! widths differ, `norm_topk_prob` on, a tied head beside a stray
//! `lm_head.weight`). Each loads through [`LmToy::load`], so the reader and
//! the loader (its expert stacking) are under test too.

use serial_test::serial;

use crate::{
    blocks::transformers::models::language_decoder::{
        LmKvForwardHidden,
        testing::LmToy,
    },
    kits::{
        language::generation::attention_lm::pretrained::OlmoeConstructConfig,
        support::pretrained::testing::assert_lm_toys,
    },
    support::testing::{
        BF16_MOE_TOY_FRACTION,
        guarded_performance_device,
        testdata,
    },
};

/// The toys under `testdata/olmo/`.
const TOYS: [&str; 2] = ["olmoe_toy", "olmoe_toy_gqa"];

/// An uncached pass is `transformers`' forward: the first two layers, the
/// first layer's experts, the normalized hidden states, and the logits.
#[test]
#[serial]
fn test_toy_forward() {
    let (device, _memory) = guarded_performance_device();
    for name in TOYS {
        let toy = LmToy::load::<OlmoeConstructConfig>(&testdata!("olmo"), name, &device);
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

/// The checks every attention-cached toy shares ([`assert_lm_toys`]): a
/// cached decode through every storage, the bf16 run within
/// [`BF16_MOE_TOY_FRACTION`] of the largest logit, and the header check.
#[test]
#[serial]
fn test_toy_checks() {
    assert_lm_toys::<OlmoeConstructConfig>(&testdata!("olmo"), &TOYS, BF16_MOE_TOY_FRACTION);
}
