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
//! a head of its own. Each loads through [`LmToy::load`], so the kit's reader
//! and loader are under test too.

use serial_test::serial;

use crate::{
    blocks::transformers::models::language_decoder::{
        LmKvForwardHidden,
        testing::LmToy,
    },
    kits::{
        language::generation::attention_lm::pretrained::LlamaConstructConfig,
        support::pretrained::testing::{
            LmToyLoadOptions,
            assert_lm_toys,
        },
    },
    support::testing::{
        BF16_TOY_FRACTION,
        guarded_performance_device,
        testdata,
    },
};

/// The toys under `testdata/llama/`.
const TOYS: [&str; 3] = ["toy", "toy_llama3", "toy_yarn"];

/// An uncached pass is `transformers`' forward: the first layer, the
/// normalized hidden states, and the head's logits, tied or its own.
#[test]
#[serial]
fn test_toy_forward() {
    let (device, _memory) = guarded_performance_device();
    for name in TOYS {
        check_forward(&LmToy::load::<LlamaConstructConfig>(
            &testdata!("llama"),
            name,
            &device,
        ));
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
    let dir = testdata!("llama");
    for name in TOYS {
        let rows = LmToy::load::<LlamaConstructConfig>(&dir, name, &device)
            .model
            .embedding
            .weight
            .n_rows()
            .div_ceil(3);
        let toy = LmToy::load_with::<LlamaConstructConfig>(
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
/// [`BF16_TOY_FRACTION`] of the largest logit, and the header check.
#[test]
#[serial]
fn test_toy_checks() {
    assert_lm_toys::<LlamaConstructConfig>(&testdata!("llama"), &TOYS, BF16_TOY_FRACTION);
}
