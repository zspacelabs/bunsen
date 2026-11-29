//! The toy talker against `qwen_tts`' own.
//!
//! `testdata/qwen3_tts/toy.safetensors` holds a tiny
//! `Qwen3TTSForConditionalGeneration` under the model file's names and, per
//! prompt mode, the talker's prefill input, each decode step's input and its
//! raw logits at the prefill and at each step, computed in float64
//! (`tools/gen_qwen3_tts_toy_fixtures.py`); and the first mode's prefill
//! through the stack. The geometry comes from `toy.config.json`'s
//! `model.talker_config`, and the weights load through
//! [`load_talker_tensors`].

use core::ops::Range;

use burn::prelude::*;
use serial_test::serial;

use crate::{
    blocks::transformers::embedding::RotarySet,
    burner::module::ModuleInit,
    kits::{
        speech::tts::qwen3_tts::{
            blocks::Qwen3TtsTalker,
            interop::qwen_tts::*,
        },
        support::transformers::interop::TransformersConfigJson,
    },
    ops::transformers::attention::{
        KVCache,
        KVCacheConfig,
        KVCacheModel,
        testing::{
            DecoderToy,
            check_decoder_toy,
        },
    },
    support::testing::{
        ToyFixture,
        assert_io_close,
        guarded_performance_device,
        performance_device,
        testdata,
    },
};

/// The fixture's prompt modes.
pub(crate) const MODES: [&str; 6] = [
    "english",
    "english_upfront",
    "auto",
    "dialect",
    "instructed",
    "described",
];

fn load() -> (Qwen3TtsTalker, ToyFixture) {
    let device = performance_device();
    let dir = testdata!("qwen3_tts");
    let json = TransformersConfigJson::parse(
        &std::fs::read_to_string(dir.join("toy.config.json")).expect("read the toy config"),
    )
    .expect("parse the toy config");
    let section = json
        .section("model")
        .and_then(|model| model.section("talker_config"))
        .expect("the toy's talker_config");
    let config = talker_config(&section).expect("the toy's config");
    let mut fixture = ToyFixture::load(dir.join("toy.safetensors"), &device);
    let mut model: Qwen3TtsTalker = config.init(&device);
    load_talker_tensors(&mut model, fixture.take_weights(), None).expect("load the toy weights");
    (model, fixture)
}

/// The first mode's prefill, through the stack and its final norm.
#[test]
#[serial]
fn test_toy_prefill_hidden() {
    let (_device, _memory) = guarded_performance_device();
    let (talker, fixture) = load();
    let embeds = fixture.io::<3>("english.prompt_embeds");
    let r_emb = talker.rotary(embeds.dims()[1], fixture.device());
    assert_io_close(
        "prefill hidden",
        talker.forward_hidden(embeds, &r_emb, None),
        fixture.io("prefill.norm"),
    );
}

/// Every mode's take: the prefill's last logits and each step's, uncached
/// over the whole take and through a KV cache of every storage.
#[test]
#[serial]
fn test_toy_take_logits() {
    let (_device, _memory) = guarded_performance_device();
    let (talker, fixture) = load();
    for mode in MODES {
        let io = |name: &str| format!("{mode}.{name}");
        let prompt = fixture.io::<3>(&io("prompt_embeds"));
        let steps = fixture.io::<2>(&io("step_embeds")).unsqueeze_dim::<3>(0);
        let expected = fixture.io::<2>(&io("talker_logits")).unsqueeze_dim::<3>(0);
        let prompt_len = prompt.dims()[1];
        let rows = Tensor::cat(vec![prompt, steps], 1);
        let take = TakeToy {
            talker: &talker,
            r_emb: talker.rotary(rows.dims()[1], fixture.device()),
            rows,
            prompt_len,
        };
        check_decoder_toy(&take, expected.clone(), expected, prompt_len);
    }
}

/// A take as a decoder toy: the talker over the prompt and then the steps,
/// a row at a time once the prompt is prefilled. Its logits start at the
/// prompt's last row, the first the take samples from, as the fixture's do.
struct TakeToy<'a> {
    talker: &'a Qwen3TtsTalker,
    rows: Tensor<3>,
    r_emb: RotarySet,
    prompt_len: usize,
}

impl DecoderToy for TakeToy<'_> {
    fn positions(&self) -> usize {
        self.rows.dims()[1]
    }

    fn kv_cache_config(&self) -> KVCacheConfig {
        self.talker.kv_cache_config()
    }

    fn logits(
        &self,
        range: Range<usize>,
        cache: Option<&mut KVCache>,
    ) -> Tensor<3> {
        let skip = (self.prompt_len - 1).saturating_sub(range.start);
        let rows = self.rows.clone().slice_dim(1, range);
        let logits = self
            .talker
            .logits(self.talker.forward_hidden(rows, &self.r_emb, cache));
        logits.slice_dim(1, skip..)
    }
}
