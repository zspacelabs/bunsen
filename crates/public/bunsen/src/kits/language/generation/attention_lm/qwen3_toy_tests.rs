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
//! tensor per expert. Each loads through [`LmToy::load`], so the kit's reader
//! and loader are under test too.

use serial_test::serial;

use crate::{
    blocks::transformers::models::language_decoder::{
        LmKvForwardHidden,
        testing::LmToy,
    },
    kits::{
        language::generation::attention_lm::pretrained::Qwen3ConstructConfig,
        support::pretrained::testing::{
            LmToyLoadOptions,
            assert_lm_toys,
        },
    },
    support::testing::{
        BF16_MOE_TOY_FRACTION,
        BF16_TOY_FRACTION,
        guarded_performance_device,
        testdata,
    },
};

/// The dense toys under `testdata/qwen3/`: one tied and one untied.
const DENSE_TOYS: [&str; 2] = ["toy", "toy_untied"];

/// The Qwen3 MoE toys under `testdata/qwen3/`
/// (`validation/tools/gen_qwen3_moe_toy_fixtures.py`), the middle of their
/// three layers dense, their experts stored one tensor per expert;
/// `norm_topk_prob` on, tied, and off, untied.
const MOE_TOYS: [&str; 2] = ["toy_moe", "toy_moe_unnormalized"];

/// Every toy under `testdata/qwen3/`: [`DENSE_TOYS`], then [`MOE_TOYS`].
fn toys() -> impl Iterator<Item = &'static str> {
    DENSE_TOYS.into_iter().chain(MOE_TOYS)
}

/// An uncached pass is `transformers`' forward: the first layer, the
/// normalized hidden states, and the head's logits, tied or its own.
#[test]
#[serial]
fn test_toy_forward() {
    let (device, _memory) = guarded_performance_device();
    for name in toys() {
        check_forward(&LmToy::load::<Qwen3ConstructConfig>(
            &testdata!("qwen3"),
            name,
            &device,
        ));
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
    let dir = testdata!("qwen3");
    for name in toys() {
        let whole = LmToy::load::<Qwen3ConstructConfig>(&dir, name, &device);
        let rows = whole.model.embedding.weight.n_rows().div_ceil(3);
        let toy = LmToy::load_with::<Qwen3ConstructConfig>(
            &dir,
            name,
            &device,
            &LmToyLoadOptions::default().with_chunk_rows(rows),
        );
        assert_eq!(toy.model.embedding.weight.chunk_rows().len(), 3, "{name}");
        check_forward(&toy);
    }
}

/// The checks every attention-cached toy shares ([`assert_lm_toys`]): a
/// cached decode through every storage, the bf16 run within
/// [`BF16_TOY_FRACTION`] of the largest logit ([`BF16_MOE_TOY_FRACTION`] for
/// a MoE toy, whose routing bf16 can flip), and the header check.
#[test]
#[serial]
fn test_toy_checks() {
    let dir = testdata!("qwen3");
    assert_lm_toys::<Qwen3ConstructConfig>(&dir, &DENSE_TOYS, BF16_TOY_FRACTION);
    assert_lm_toys::<Qwen3ConstructConfig>(&dir, &MOE_TOYS, BF16_MOE_TOY_FRACTION);
}
