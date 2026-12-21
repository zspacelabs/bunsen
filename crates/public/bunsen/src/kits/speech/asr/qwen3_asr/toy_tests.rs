//! The toy model against `transformers`' own forward.
//!
//! `testdata/qwen3_asr/toy.safetensors` holds a tiny seeded
//! `Qwen3ASRForConditionalGeneration`'s weights and its answers, computed in
//! float64 (`validation/tools/gen_qwen3_asr_toy_fixtures.py`). The weights load
//! through [`load_qwen3_asr_tensors`], so the loader is under test too.

use core::ops::Range;

use burn::{
    module::Module,
    prelude::*,
    tensor::DType,
};
use serial_test::serial;

use super::{
    Qwen3AsrConstruct,
    Qwen3AsrGreedyDecoderConfig,
    Qwen3AsrPromptConfig,
    blocks::{
        Qwen3Asr,
        Qwen3AsrAudioEncoderConfig,
        Qwen3AsrConfig,
    },
    interop::transformers::load_qwen3_asr_tensors,
};
use crate::{
    blocks::transformers::{
        attention::csa::QkNormPlacement,
        models::language_decoder::LmKvForwardHidden,
    },
    burner::module::{
        DTypeMapper,
        ModuleInit,
    },
    errors::{
        BunsenErrorCategory,
        testing::ErrorMatcher,
    },
    kits::{
        language::generation::attention_lm::AttentionLmContractConfig,
        speech::asr::qwen3_asr::blocks::Qwen3AsrFrontEndConfig,
    },
    ops::transformers::attention::{
        KVCache,
        KVCacheConfig,
        KVCacheModel,
        testing::{
            DecoderToy,
            assert_decoder_toy,
        },
    },
    support::testing::{
        BF16_TOY_FRACTION,
        ToyFixture,
        assert_close_to_largest,
        cpu_device,
        guarded_performance_device,
        performance_device,
        tensor_to_vec_as,
        testdata,
    },
};

/// The audio placeholder of the toy's prompt.
const AUDIO_TOKEN: usize = 7;

/// The valid mel frames of the toy's input.
const FEATURE_LEN: usize = 250;

/// `toy.json`'s config.
fn toy_config() -> Qwen3AsrConfig {
    Qwen3AsrConfig::new(
        Qwen3AsrAudioEncoderConfig::new(16, 32, 4, 64, 2, 8).with_n_window_infer(200),
        AttentionLmContractConfig::new(50, 24, 2, 4, 2, 8, 48)
            .with_rope_theta(1_000_000.0)
            .with_tied_head(true)
            .with_qk_norm(Some(QkNormPlacement::BeforeRope)),
    )
    .with_audio_token(AUDIO_TOKEN)
}

struct Toy {
    model: Qwen3Asr,
    fixture: ToyFixture,
    device: Device,
}

impl Toy {
    fn load() -> Self {
        Self::load_on(&performance_device())
    }

    fn load_on(device: &Device) -> Self {
        let path = testdata!("qwen3_asr/toy.safetensors");
        let mut fixture = ToyFixture::load(path, device);
        let device = device.clone();
        let mut model: Qwen3Asr = toy_config().init(&device);
        let applied = load_qwen3_asr_tensors(&mut model, fixture.take_weights(), None)
            .expect("load the toy weights");
        assert!(applied.unused.is_empty(), "unused: {:?}", applied.unused);
        Self {
            model,
            fixture,
            device,
        }
    }

    fn io<const D: usize>(
        &self,
        key: &str,
    ) -> Tensor<D> {
        self.fixture.io(key)
    }

    fn features(&self) -> Tensor<2> {
        let f: Tensor<3> = self.io("features");
        let [_, m, t] = f.dims();
        f.reshape([m, t])
    }

    fn ids(&self) -> Vec<usize> {
        let ids: Tensor<2> = self.io("input_ids");
        tensor_to_vec_as::<f32, _>(&ids)
            .into_iter()
            .map(|v| v as usize)
            .collect()
    }
}

/// The text model over the toy's prompt, its audio frames placed.
struct PromptToy<'a> {
    toy: &'a Toy,
    embeds: Tensor<3>,
}

impl DecoderToy for PromptToy<'_> {
    fn positions(&self) -> usize {
        self.embeds.dims()[1]
    }

    fn kv_cache_config(&self) -> KVCacheConfig {
        self.toy.model.language_model.kv_cache_config()
    }

    fn logits(
        &self,
        range: Range<usize>,
        cache: Option<&mut KVCache>,
    ) -> Tensor<3> {
        let lm = &self.toy.model.language_model;
        let r_emb = lm.rotary(self.positions(), &self.toy.device);
        lm.logits(lm.forward_hidden(self.embeds.clone().slice_dim(1, range), &r_emb, cache))
    }
}

/// The audio tower matches the toy fixture at the stem, the first layer, the
/// whole tower and the projector.
#[test]
#[serial]
fn test_toy_audio_tower() {
    let (_device, _memory) = guarded_performance_device();
    let toy = Toy::load();
    let tower = &toy.model.audio_tower;
    let stem = tower.stem(toy.features(), FEATURE_LEN);
    toy.fixture.assert_io("", "conv", stem.clone());

    let n = stem.dims()[0];
    let layer0 = tower.stack.layers[0].forward(
        stem.unsqueeze_dim(0),
        tower.stack.rotary(n, &toy.device).for_layer(0),
        &mut None,
    );
    toy.fixture
        .assert_io("", "audio_layer0", layer0.squeeze_dim::<2>(0));

    let audio = tower.forward(toy.features(), FEATURE_LEN);
    toy.fixture.assert_io("", "audio", audio.clone());
    toy.fixture.assert_io(
        "",
        "audio_projected",
        toy.model.multi_modal_projector.forward(audio),
    );
}

/// The text model matches the toy fixture at the first layer, the final hidden
/// states and the logits, on the spliced prompt embeddings.
#[test]
#[serial]
fn test_toy_text_model() {
    let (_device, _memory) = guarded_performance_device();
    let toy = Toy::load();
    let audio = toy.model.encode_audio(toy.features(), FEATURE_LEN);
    let embeds = toy.model.prompt_embeds(&toy.ids(), audio).unwrap();
    let lm = &toy.model.language_model;
    let seq = embeds.dims()[1];
    let r_emb = lm.rotary(seq, &toy.device);

    let layer0 = lm.decoder.stack.layers[0].forward(embeds.clone(), r_emb.for_layer(0), &mut None);
    toy.fixture.assert_io("", "text_layer0", layer0);
    let hidden = lm.forward_hidden(embeds.clone(), &r_emb, None);
    toy.fixture.assert_io("", "text_hidden", hidden);
    toy.fixture
        .assert_io("", "logits", toy.model.forward_logits(embeds));
}

/// A prompt with the wrong number of placeholders is refused.
#[test]
#[serial]
fn test_prompt_must_match_audio() {
    let (_device, _memory) = guarded_performance_device();
    let toy = Toy::load();
    let audio = toy.model.encode_audio(toy.features(), FEATURE_LEN);
    ErrorMatcher::constraint().assert_err(&toy.model.prompt_embeds(&[1, AUDIO_TOKEN, 2], audio));
}

/// A prefill and then one step per position, through a cache of every
/// storage that starts too small and grows, is `transformers`' uncached
/// forward over the prompt.
#[test]
#[serial]
fn test_toy_text_cached_decode() {
    let (_device, _memory) = guarded_performance_device();
    let toy = Toy::load();
    let audio = toy.model.encode_audio(toy.features(), FEATURE_LEN);
    let embeds = toy.model.prompt_embeds(&toy.ids(), audio).unwrap();
    let logits: Tensor<3> = toy.io("logits");
    assert_decoder_toy(&PromptToy { toy: &toy, embeds }, logits.clone(), logits, 3);
}

/// The cached decode chooses, at every step, the argmax an uncached forward
/// over the same tokens chooses.
#[test]
#[serial]
fn test_toy_cached_decode_matches_uncached() {
    let (_device, _memory) = guarded_performance_device();
    let toy = Toy::load();
    let audio = toy.model.encode_audio(toy.features(), FEATURE_LEN);
    let mut embeds = toy.model.prompt_embeds(&toy.ids(), audio).unwrap();
    let generated = Qwen3AsrGreedyDecoderConfig::new(vec![])
        .with_max_new_tokens(6)
        .decode(&toy.model, embeds.clone());
    assert_eq!(generated.len(), 6);

    let lm = &toy.model.language_model;
    for &token in &generated {
        let logits = toy.model.forward_logits(embeds.clone());
        let n = logits.dims()[1];
        let expected = logits.slice_dim(1, n - 1..n).argmax(2).into_scalar::<i64>() as usize;
        assert_eq!(token, expected);
        let next =
            Tensor::<2, Int>::from_data(TensorData::new(vec![token as i64], [1, 1]), &toy.device);
        embeds = Tensor::cat(vec![embeds, lm.embed(next)], 1);
    }
}

/// A vocabulary spelling each of the toy's 50 ids as ` t<id>`.
fn toy_vocab() -> crate::kits::support::tokens::ByteLevelVocabulary {
    let entries: Vec<String> = (0..50).map(|k| format!("\"Ġt{k}\": {k}")).collect();
    crate::kits::support::tokens::ByteLevelVocabulary::from_vocab_json(
        &format!("{{{}}}", entries.join(", ")),
        None,
    )
    .unwrap()
}

/// The construct runs the toy end to end, from samples to a parsed transcript;
/// its reply parses as the prompt parses it.
#[test]
#[serial]
fn test_toy_construct() {
    let (_device, _memory) = guarded_performance_device();
    let toy = Toy::load();
    let device = toy.device.clone();
    let construct = Qwen3AsrConstruct {
        model: toy.model,
        front_end: Qwen3AsrFrontEndConfig::new()
            .with_n_mels(16)
            .with_chunk_seconds(1)
            .init(&device),
        vocab: toy_vocab(),
        prompt: Qwen3AsrPromptConfig::new(vec![1, 2], vec![3, 4], 5),
        decoder: Qwen3AsrGreedyDecoderConfig::new(vec![6]).with_max_new_tokens(4),
        policy: Default::default(),
        presets: Default::default(),
    };
    let samples: Vec<f32> = (0..40_000)
        .map(|k| 0.1 * ((k as f32) * 0.05).sin())
        .collect();

    let one = construct.transcribe(&samples[..16_000], &device).unwrap();
    assert!(!one.tokens.is_empty() && one.tokens.len() <= 4);
    let expected = construct
        .prompt
        .parse(one.tokens.clone(), &[6], &construct.vocab)
        .unwrap();
    assert_eq!(one, expected);
}

/// The toy as a construct, the features of a second of a tone and their
/// valid frames, and the construct's greedy reply to them.
fn attention_case() -> (Qwen3AsrConstruct, Tensor<2>, usize, Vec<usize>) {
    let toy = Toy::load();
    let device = toy.device.clone();
    let construct = Qwen3AsrConstruct {
        model: toy.model,
        front_end: Qwen3AsrFrontEndConfig::new()
            .with_n_mels(16)
            .with_chunk_seconds(1)
            .init(&device),
        vocab: toy_vocab(),
        prompt: Qwen3AsrPromptConfig::new(vec![1, 2], vec![3, 4], 5),
        decoder: Qwen3AsrGreedyDecoderConfig::new(vec![6]).with_max_new_tokens(4),
        policy: Default::default(),
        presets: Default::default(),
    };
    let samples: Vec<f32> = (0..16_000)
        .map(|k| 0.1 * ((k as f32) * 0.05).sin())
        .collect();
    let (features, valid) = construct.front_end.forward(&samples, &device).unwrap();
    let reply = construct
        .transcribe_features(features.clone(), valid)
        .unwrap()
        .tokens;
    (construct, features, valid, reply)
}

/// A reply's attention onto the audio comes from the positions that predict
/// it: an uncached pass over the prompt and the reply predicts the reply, and
/// each row is part of a distribution.
#[test]
#[serial]
fn test_toy_audio_attention() {
    let (_device, _memory) = guarded_performance_device();
    use super::blocks::{
        Qwen3AsrAudioEncoderMeta,
        Qwen3AsrMeta,
    };

    let (construct, features, valid, reply) = attention_case();
    let n_audio = construct.model.audio_tower.output_len(valid);

    let layers = [1, 0];
    let weights = construct
        .audio_attention(features.clone(), valid, &reply, &layers)
        .unwrap();
    assert_eq!(weights.len(), 2);
    for w in &weights {
        assert_eq!(w.dims()[1..], [reply.len(), n_audio]);
        let sums: Vec<f32> = w.clone().sum_dim(2).into_data().try_to_vec().unwrap();
        assert!(
            sums.iter().all(|&m| (0.0..=1.0 + 1e-5).contains(&m)),
            "{sums:?}"
        );
    }

    let audio = construct.model.encode_audio(features, valid);
    let mut ids = construct
        .prompt
        .prompt(n_audio, construct.model.audio_token());
    let rows = ids.len() - 1;
    ids.extend_from_slice(&reply[..reply.len() - 1]);
    let logits = construct
        .model
        .forward_logits(construct.model.prompt_embeds(&ids, audio).unwrap());
    let predicted: Vec<i64> = logits
        .slice_dim(1, rows..rows + reply.len())
        .argmax(2)
        .into_data()
        .convert::<i64>()
        .try_to_vec()
        .unwrap();
    let reply: Vec<i64> = reply.iter().map(|&t| t as i64).collect();
    assert_eq!(predicted, reply);
}

/// `token_frames` refuses a head past the text model's two layers or four
/// heads as `Constraint`, and gives one frame per reply token.
#[test]
#[serial]
fn test_toy_token_frames() {
    let (_device, _memory) = guarded_performance_device();
    let (construct, features, valid, reply) = attention_case();

    // a head past the text model's two layers or four heads is refused
    for heads in [[(2, 0)], [(0, 4)]] {
        assert_eq!(
            construct
                .token_frames(features.clone(), valid, &reply, &heads)
                .unwrap_err()
                .category(),
            BunsenErrorCategory::Constraint
        );
    }
    assert_eq!(
        construct
            .token_frames(features, valid, &reply, &[(1, 3), (0, 0)])
            .unwrap()
            .len(),
        reply.len()
    );
}

/// bf16 parameters on an f32 CPU device, as a `LoadPolicy::as_stored` load
/// places them, fed f32 features: the model runs end to end with no mixed
/// op, which burn-flex refuses, so a missed cast fails here; the logits
/// land near the f32 toy's.
#[test]
#[serial]
fn test_toy_mixed_dtype() {
    let toy = Toy::load_on(&cpu_device());
    let half = toy.model.clone().map(&mut DTypeMapper::new(DType::BF16));
    let audio = half.encode_audio(toy.features(), FEATURE_LEN);
    let embeds = half.prompt_embeds(&toy.ids(), audio).unwrap();
    let logits = half.forward_logits(embeds);
    assert_close_to_largest("bf16 logits", logits, toy.io("logits"), BF16_TOY_FRACTION);
}
