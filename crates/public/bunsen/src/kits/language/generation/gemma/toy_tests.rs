//! The toy models against `transformers`' own forward.
//!
//! `testdata/gemma/` holds four tiny seeded Gemmas' weights and their
//! answers, computed in float64 (`validation/tools/gen_gemma_toy_fixtures.py`):
//! two Gemma 3s (grouped-query and multi-query), a Gemma 2 and a Gemma 1, each
//! with the features of its generation set to bind (a window of 4 against 16
//! tokens, a `query_pre_attn_scalar` that is not the head width, a linear
//! factor on the global table alone, caps of 2 and 3, random norm weights).
//! Each loads through [`LmToy::load`], so the kit's reader and loader are
//! under test too.

use serial_test::serial;

use crate::{
    blocks::transformers::models::language_decoder::{
        LmKvForwardHidden,
        testing::LmToy,
    },
    kits::{
        language::generation::gemma::pretrained::GemmaConstructConfig,
        support::pretrained::testing::assert_lm_toys,
    },
    support::testing::{
        BF16_TOY_FRACTION,
        guarded_performance_device,
        testdata,
    },
};

/// The toys: their names under `testdata/gemma/`.
const TOYS: [&str; 4] = ["gemma3_toy", "gemma3_toy_mqa", "gemma2_toy", "gemma_toy"];

/// An uncached pass is `transformers`' forward: the first layer, the
/// normalized hidden states, and the logits.
#[test]
#[serial]
fn test_toy_forward() {
    let (device, _memory) = guarded_performance_device();
    for name in TOYS {
        let toy = LmToy::load::<GemmaConstructConfig>(&testdata!("gemma"), name, &device);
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

/// The checks every attention-cached toy shares ([`assert_lm_toys`]): a
/// cached decode through every storage (past the window, the sliding
/// layers' caches keep only it), the bf16 run within [`BF16_TOY_FRACTION`]
/// of the largest logit, and the header check.
#[test]
#[serial]
fn test_toy_checks() {
    assert_lm_toys::<GemmaConstructConfig>(&testdata!("gemma"), &TOYS, BF16_TOY_FRACTION);
}
