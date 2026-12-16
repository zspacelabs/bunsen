//! The engine on the toy fixtures: the language model's half
//! ([`generate_codes`](Zonos3Engine::generate_codes)) on the toy LM, the
//! codec's half ([`render`](Zonos3Engine::render)) on the toy codec, whose
//! codebooks differ from the LM's; and the TTS driver over it.

use alloc::{
    collections::BTreeMap,
    sync::Arc,
};
use std::path::PathBuf;

use serial_test::serial;

use super::*;
use crate::{
    errors::{
        BunsenErrorCategory,
        testing::ErrorMatcher,
    },
    kits::{
        speech::tts::{
            driver::{
                TTS_VOICE_REFERENCE_VERSION,
                TtsClipRecord,
                TtsCloneMode,
                TtsDriver,
                TtsDriverConfig,
                TtsEngine,
                TtsReferenceClip,
                TtsRequest,
                TtsSamplingOverrides,
                TtsSynthesizer,
                TtsVoiceChoice,
                TtsVoiceReference,
                TtsVoiceReferenceRecord,
                testing::{
                    AudioMatcher,
                    assert_stream_is_synthesis,
                },
            },
            zonos3::{
                Zonos3Construct,
                Zonos3Policy,
                Zonos3SpeakerPart,
                interop::zonos::Zonos3GenerationMirror,
                prompt::{
                    Zonos3PromptConfig,
                    Zonos3Speaker,
                },
                testing::{
                    Zonos3SpeakerToy,
                    Zonos3Toy,
                },
                voices::Zonos3Voice,
            },
        },
        support::tokens::testing::ToyTokenizer,
    },
    support::testing::{
        expect_variant,
        guarded_performance_device,
        performance_device,
        tensor_to_vec_as,
        testdata,
    },
};

/// Each byte `4 + byte % 16`, within the toy's 20 text ids.
const BYTES: ToyTokenizer = ToyTokenizer::new(4, 16, 20);

fn generation() -> Zonos3GenerationMirror {
    Zonos3GenerationMirror {
        decode_context_frames: 30,
        headroom_db: 3.0,
        languages: BTreeMap::new(),
        markup_tags: Vec::new(),
        min_p: 0.0,
        output_limit_dbfs: -1.0,
        overlap_frames: 4,
        repetition_codebooks: 6,
        repetition_penalty: 2.4,
        repetition_window: 96,
        silence_frame: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        silence_prefill_frames: 3,
        silence_prefill_max_frames: 30,
        temperature: 0.75,
        top_p: 0.69,
        topk: 80,
    }
}

/// The toy LM and codec as a construct, with one stock voice, `Toy`, and
/// the release's languages `generation` gives.
fn construct_with(generation: &Zonos3GenerationMirror) -> Zonos3Construct {
    let toy = Zonos3Toy::load(testdata!("zonos3"), &performance_device());
    let lm_json = toy.lm_mirror();
    let (lm_config, lm) = toy.lm(None);
    let (codec_config, codec) = toy.codec();

    let prompt = Zonos3PromptConfig::new(
        &lm_config,
        lm_json.text_vocab as u32,
        generation.silence_frame.clone(),
        900,
    );
    let voices = BTreeMap::from([(
        "Toy".to_string(),
        Zonos3Voice {
            codes: (0..4).map(|f| vec![f as u32 % 16; 10]).collect(),
            embedding: vec![0.1; 8],
            info: None,
        },
    )]);
    Zonos3Construct {
        lm,
        lm_config,
        codec,
        codec_config,
        prompt,
        engine_config: generation.engine_config(),
        language_tags: generation.language_tags().expect("the toy's languages"),
        sample_rate: 44_100,
        voices,
        conditions: vec![crate::kits::speech::tts::zonos3::prompt::Zonos3Condition {
            name: "rate".into(),
            edges: vec![1.0, 2.0],
        }],
        tokenizer: PathBuf::new(),
        speaker: None,
        policy: Default::default(),
        presets: Default::default(),
    }
}

/// The toy construct, under the toy release's [`generation`].
fn construct() -> Zonos3Construct {
    construct_with(&generation())
}

/// The engine, its default voice the toy's.
fn engine(config: Zonos3EngineConfig) -> Zonos3Engine<ToyTokenizer> {
    Zonos3Engine::try_new(
        Arc::new(construct()),
        BYTES,
        config.with_default_voice("Toy".to_string()),
    )
    .expect("the toy engine")
}

/// `generate_codes` stops at the config's frame bound or at the end of audio,
/// starts the frames at 0 when the prefill is under the overlap, emits only
/// audio codes, repeats under a seed, and takes a request's tighter bound.
#[test]
#[serial]
fn test_generate_codes() {
    let (_device, _memory) = guarded_performance_device();
    let engine = engine(generation().engine_config().with_max_new_frames(Some(12)));
    let request = Zonos3Request::new("hello", engine.voice_reference("Toy").unwrap()).with_seed(7);
    let codes = engine.generate_codes(&request).unwrap();
    assert!(codes.rows <= 12);
    assert!(codes.rows == 12 || codes.stop == crate::kits::speech::tts::TtsStop::End);
    assert_eq!(codes.start, 0, "the prefill of 3 is under the overlap of 4");
    assert!(
        codes
            .frames
            .iter()
            .all(|f| f.len() == 10 && f.iter().all(|&c| c < 16)),
        "codes alone, before the end of audio: {:?}",
        codes.frames
    );
    assert_eq!(engine.generate_codes(&request).unwrap(), codes, "seeded");
    let shorter = engine
        .generate_codes(&request.clone().with_max_frames(5))
        .unwrap();
    assert!(shorter.rows <= 5, "the request's bound under the config's");
}

/// With no silence prefill and an embedding speaker, the prompt ends in a text
/// row and generation still emits bounded audio codes.
#[test]
#[serial]
fn test_generate_codes_cold() {
    let (_device, _memory) = guarded_performance_device();
    // No silence prefill and no speaker: the prompt ends in a text row.
    let engine = engine(
        Zonos3EngineConfig::new()
            .with_silence_prefill_frames(0)
            .with_max_new_frames(Some(14)),
    );
    let codes = engine
        .generate_codes(
            &Zonos3Request::new("hi", Zonos3Speaker::Embedding(vec![0.5; 8])).with_seed(3),
        )
        .unwrap();
    assert!(codes.rows >= 1 && codes.rows <= 14);
    assert!(codes.frames.iter().all(|f| f.iter().all(|&c| c < 16)));
}

/// The engine refuses a silence prefill past its maximum (`Constraint`), a
/// missing default voice and an unknown one (`Absent`), and a text past the
/// model's context (`Constraint`).
#[test]
#[serial]
fn test_refusals() {
    let (_device, _memory) = guarded_performance_device();
    let new =
        |config: Zonos3EngineConfig| Zonos3Engine::try_new(Arc::new(construct()), BYTES, config);
    let error = new(Zonos3EngineConfig::new()
        .with_default_voice("Toy".to_string())
        .with_silence_prefill_frames(31))
    .unwrap_err();
    ErrorMatcher::constraint().assert(&error);
    let error = new(Zonos3EngineConfig::new()).unwrap_err();
    // no stock voice Savannah
    ErrorMatcher::absent().assert(&error);

    let engine = engine(Zonos3EngineConfig::new());
    assert_eq!(
        engine.voice_reference("Nobody").unwrap_err().category(),
        BunsenErrorCategory::Absent
    );
    // The toy's context is 256 rows.
    let long = "x".repeat(300);
    let error = engine
        .generate_codes(&Zonos3Request::new(long, Zonos3Speaker::None))
        .unwrap_err();
    ErrorMatcher::constraint().assert(&error);
}

/// A stock voice speaks in the config's speaker mode: its reference codes by
/// default, its embedding in embedding mode; `voice_reference` is the codes
/// whatever the mode.
#[test]
#[serial]
fn test_speaker_mode() {
    let (_device, _memory) = guarded_performance_device();
    let reference = engine(Zonos3EngineConfig::new());
    let toy = reference.stock_voice("Toy").unwrap().clone();
    assert_eq!(
        reference.resolve_voice(&TtsVoiceChoice::Default).unwrap(),
        Zonos3Speaker::Codes(toy.codes.clone())
    );
    let embedding =
        engine(Zonos3EngineConfig::new().with_speaker_mode(Zonos3SpeakerMode::Embedding));
    assert_eq!(
        embedding
            .resolve_voice(&TtsVoiceChoice::Stock("Toy".into()))
            .unwrap(),
        Zonos3Speaker::Embedding(toy.embedding)
    );
    assert_eq!(
        embedding.voice_reference("Toy").unwrap(),
        Zonos3Speaker::Codes(toy.codes)
    );
    let codes = embedding
        .generate_codes(
            &Zonos3Request::new("hi", embedding.stock_speaker("Toy").unwrap()).with_seed(5),
        )
        .unwrap();
    assert!(codes.rows >= 1);
}

/// A condition's value is bucketed by its edges, in table order; one not
/// given is the unknown bucket; one the release does not have is refused.
#[test]
#[serial]
fn test_conditions() {
    let (_device, _memory) = guarded_performance_device();
    let engine = engine(Zonos3EngineConfig::new());
    assert_eq!(engine.condition_buckets, [None]);
    for (value, bucket) in [(0.5, 0), (1.0, 1), (1.5, 1), (2.5, 2)] {
        let engine = self::engine(
            Zonos3EngineConfig::new().with_conditions(BTreeMap::from([("rate".into(), value)])),
        );
        assert_eq!(engine.condition_buckets, [Some(bucket)], "{value}");
    }
    let error = Zonos3Engine::try_new(
        Arc::new(construct()),
        BYTES,
        Zonos3EngineConfig::new()
            .with_default_voice("Toy".to_string())
            .with_conditions(BTreeMap::from([("pitch".into(), 1.0)])),
    )
    .unwrap_err();
    ErrorMatcher::absent().assert(&error);
}

/// The default policy leaves the release's engine settings as they are,
/// as the speak flags' defaults did; a policy sets its conditions, and its
/// silence prefill and speaker mode over the release's.
#[test]
#[serial]
fn test_policy() {
    let (_device, _memory) = guarded_performance_device();
    let release = format!("{:?}", construct().engine_config);
    let default = construct().with_policy(Zonos3Policy::default(), Default::default());
    assert_eq!(format!("{:?}", default.engine_config), release);
    assert_eq!(default.engine_config.silence_prefill_frames, 3);
    assert_eq!(default.engine_config.speaker_mode, Zonos3SpeakerMode::Codes);
    assert!(default.engine_config.conditions.is_empty());

    let policy = Zonos3Policy {
        conditions: BTreeMap::from([("rate".into(), 1.5)]),
        silence_prefill_frames: Some(5),
        speaker_mode: Some(Zonos3SpeakerMode::Embedding),
    };
    let set = construct().with_policy(policy.clone(), Default::default());
    assert_eq!(set.policy, policy);
    assert_eq!(set.engine_config.conditions, policy.conditions);
    assert_eq!(set.engine_config.silence_prefill_frames, 5);
    assert_eq!(set.engine_config.speaker_mode, Zonos3SpeakerMode::Embedding);
}

/// `render` turns frames into a hop of samples each, peaks under 1, renders no
/// frames as no samples, and refuses frames with the wrong codebook count or an
/// out-of-range code as `Constraint`.
#[test]
#[serial]
fn test_render() {
    let (_device, _memory) = guarded_performance_device();
    let engine = engine(Zonos3EngineConfig::new());
    let codes = |frames: Vec<Vec<u32>>| Zonos3Codes {
        frames,
        start: 0,
        stop: crate::kits::speech::tts::TtsStop::End,
        rows: 0,
    };
    // The toy codec reads 3 codebooks of 16 codes; its hop is 9 samples.
    let samples = engine
        .render(&codes((0..5).map(|f| vec![f, 15 - f, 7]).collect()))
        .unwrap();
    AudioMatcher::new()
        .samples(5 * 9)
        .peak_below(1.0)
        .assert(&samples);

    assert!(engine.render(&codes(Vec::new())).unwrap().is_empty());
    for bad in [vec![vec![0, 1]], vec![vec![0, 1, 16]]] {
        assert_eq!(
            engine.render(&codes(bad)).unwrap_err().category(),
            BunsenErrorCategory::Constraint
        );
    }
}

/// Through the TTS driver: the default voice is the toy's; the take's frames
/// are what it renders; `max_seconds` bounds its rows at the codec's frame
/// rate (44.1 kHz over a hop of 9, 4900 a second); a sampling override
/// reaches the sampler (greedy is seed-free); a designed voice is refused.
#[test]
#[serial]
fn test_tts_driver() {
    let (_device, _memory) = guarded_performance_device();
    let engine = engine(Zonos3EngineConfig::new());
    let capabilities = engine.capabilities().clone();
    assert_eq!(capabilities.default_voice.as_deref(), Some("Toy"));
    assert!(capabilities.stock_voices && !capabilities.instruction);
    assert_eq!(TtsEngine::voices(&engine).len(), 1);
    let driver = TtsDriver::try_new(engine, TtsDriverConfig::new()).unwrap();

    let request = TtsRequest::new("hello")
        .with_seed(7)
        .with_max_seconds(12.0 / 4900.0);
    let speech = driver.synthesize(&request).unwrap();
    expect_variant!(let [take] = speech.takes.as_slice());
    assert!(take.steps <= 12, "{take:?}");
    assert_eq!(speech.samples.len(), take.frames * 9);
    assert_eq!(speech.sample_rate, 44_100);
    assert_eq!(driver.synthesize(&request).unwrap(), speech, "seeded");

    let greedy = request.clone().with_sampling(TtsSamplingOverrides {
        temperature: Some(0.0),
        ..TtsSamplingOverrides::default()
    });
    let a = driver.synthesize(&greedy).unwrap();
    let b = driver.synthesize(&greedy.clone().with_seed(8)).unwrap();
    assert_eq!(a, b, "greedy takes ignore the seed");

    let error = driver
        .synthesize(&TtsRequest::new("hi").with_voice(TtsVoiceChoice::Described("calm".into())))
        .unwrap_err();
    ErrorMatcher::unsupported().assert(&error);
}

/// The stream is the synthesis: the same seeded takes, row for row, and
/// their samples, a frame final `n - 1` rows behind the model; over two
/// takes and their gap, sampled and greedy, the final frames decoded by the
/// default policy and a frame at a time.
#[test]
#[serial]
fn test_stream_is_the_synthesis() {
    let (_device, _memory) = guarded_performance_device();
    let driver = TtsDriver::try_new(
        engine(Zonos3EngineConfig::new()),
        TtsDriverConfig::new().with_max_take_chars(8),
    )
    .unwrap();
    let request = TtsRequest::new("hello. there.")
        .with_seed(7)
        .with_max_seconds(30.0 / 4900.0);
    let greedy = request.clone().with_sampling(TtsSamplingOverrides {
        temperature: Some(0.0),
        ..TtsSamplingOverrides::default()
    });
    for request in [request, greedy] {
        let whole = assert_stream_is_synthesis(&driver, &request, 1e-4);
        assert_eq!(whole.takes.len(), 2);
    }
}

/// `language_tag` maps a release language to its tag, passes a BCP 47 tag
/// through, and refuses anything else as `Constraint`.
#[test]
#[serial]
fn test_language_tags() {
    let (_device, _memory) = guarded_performance_device();
    let mut generation = generation();
    generation.languages = BTreeMap::from([("en_us".to_string(), "en".to_string())]);
    let construct = construct_with(&generation);
    assert_eq!(construct.language_tag("en_us").unwrap().to_string(), "en");
    assert_eq!(
        construct.language_tag("fr-FR").unwrap().to_string(),
        "fr-FR"
    );
    let error = construct.language_tag("klingonese").unwrap_err();
    ErrorMatcher::constraint().assert(&error);
}

/// The release's normalization refuses a language it has no grammar for
/// (and, without `zyphra-textnorm`, refuses to be built).
#[test]
#[serial]
fn test_release_normalization_checks_the_language() {
    let (_device, _memory) = guarded_performance_device();
    let error = zonos3_driver(engine(Zonos3EngineConfig::new()))
        .and_then(|driver| driver.synthesize(&TtsRequest::new("hi").with_language("tlh")))
        .unwrap_err();
    ErrorMatcher::unsupported().assert(&error);
}

/// `zonos3_driver` normalizes text as the release does, line breaks collapsed
/// and then Zyphra's rules, so `$5` is spoken as `five dollars`.
#[cfg(feature = "zyphra-textnorm")]
#[test]
#[serial]
fn test_release_normalization() {
    let (_device, _memory) = guarded_performance_device();
    let driver =
        zonos3_driver(engine(Zonos3EngineConfig::new())).expect("the toy driver, normalized");
    let stage = &driver.stages()[0];
    assert_eq!(stage.name(), "text: collapse-line-breaks > zyphra");
    assert_eq!(driver.engine().language().to_string(), "en-US");
    let (request, notes) = stage
        .apply(
            TtsRequest::new("It costs\n$5."),
            Some(driver.engine().language()),
        )
        .unwrap();
    assert_eq!(request.text, "It costs five dollars.");
    assert!(notes.is_empty());
}

/// The toy speaker encoder (`testdata/zonos3/speaker_toy.*`), as a
/// construct's part of the build `toy@sha256:00`.
fn toy_speaker() -> Zonos3SpeakerPart {
    let toy = Zonos3SpeakerToy::load(testdata!("zonos3"), &performance_device());
    Zonos3SpeakerPart {
        encoder: toy.encoder,
        config: toy.config,
        build: "toy@sha256:00".into(),
    }
}

/// A reference of one stereo clip: 0.5 s of two tones at 22.05 kHz.
fn stereo_reference() -> TtsVoiceReference {
    let rate = 22_050;
    let n = rate / 2;
    let tone = |hz: f32| -> Vec<f32> {
        (0..n)
            .map(|i| 0.3 * (core::f32::consts::TAU * hz * i as f32 / rate as f32).sin())
            .collect()
    };
    let record = TtsClipRecord {
        file: "a.wav".into(),
        sha256: "00".into(),
        sample_rate: rate as u32,
        channels: 2,
        samples: n,
        edits: Vec::new(),
    };
    TtsVoiceReference {
        record: TtsVoiceReferenceRecord {
            version: TTS_VOICE_REFERENCE_VERSION,
            name: None,
            transcript: None,
            language: None,
            gender: None,
            style: None,
            created_unix: None,
            clips: vec![record.clone()],
        },
        clips: vec![TtsReferenceClip {
            record,
            channels: vec![tone(220.0), tone(330.0)],
        }],
        digest: "feed".into(),
    }
}

/// With a speaker encoder, the engine clones in `embedding` mode: a reference
/// to a voice of its build, whose embedding is the encoder's of the clip
/// mixed down; the voice resolves to that embedding. A voice of another
/// build or mode, or with no embedding, is refused.
#[test]
#[serial]
fn test_build_voice() {
    let (_device, _memory) = guarded_performance_device();
    let mut construct = construct();
    construct.speaker = Some(toy_speaker());
    let engine = Zonos3Engine::try_new(
        Arc::new(construct),
        BYTES,
        Zonos3EngineConfig::new().with_default_voice("Toy".to_string()),
    )
    .unwrap();
    assert_eq!(
        engine.capabilities().clone_modes,
        vec![TtsCloneMode::clip("embedding")]
    );
    let reference = stereo_reference();
    let voice = engine.build_voice(&reference, None).unwrap();
    assert_eq!(voice.identity.family, "zonos3");
    assert_eq!(voice.identity.encoder, "toy@sha256:00");
    assert_eq!(voice.identity.mode, "embedding");
    assert_eq!(voice.identity.reference, "feed");
    let embedding = voice.f32_vector("embedding", 5).unwrap().to_vec();

    let part = engine.speaker_part().unwrap();
    let mono = reference.clips[0].mono();
    let expected = tensor_to_vec_as::<f32, _>(&part.encoder.embed(&mono, 22_050).unwrap());
    assert_eq!(
        embedding, expected,
        "the clip mixed down, then the encoder's"
    );
    assert_eq!(
        engine
            .resolve_voice(&TtsVoiceChoice::Print(voice.clone()))
            .unwrap(),
        Zonos3Speaker::Embedding(embedding)
    );

    let mut other = voice.clone();
    other.identity.encoder = "other@sha256:11".into();
    let mut mode = voice.clone();
    mode.identity.mode = "reference".into();
    for bad in [other, mode] {
        assert_eq!(
            engine
                .resolve_voice(&TtsVoiceChoice::Print(bad))
                .unwrap_err()
                .category(),
            BunsenErrorCategory::Constraint
        );
    }
    let mut empty = voice;
    empty.tensors.clear();
    assert_eq!(
        engine
            .resolve_voice(&TtsVoiceChoice::Print(empty))
            .unwrap_err()
            .category(),
        BunsenErrorCategory::Malformed
    );
    assert_eq!(
        engine
            .build_voice(&reference, Some("icl"))
            .unwrap_err()
            .category(),
        BunsenErrorCategory::Absent
    );
}

/// Without a speaker encoder, the engine clones none and speaks in no
/// voice file.
#[test]
#[serial]
fn test_build_voice_unsupported() {
    let (_device, _memory) = guarded_performance_device();
    let engine = engine(Zonos3EngineConfig::new());
    assert!(engine.capabilities().clone_modes.is_empty());
    assert_eq!(
        engine
            .build_voice(&stereo_reference(), None)
            .unwrap_err()
            .category(),
        BunsenErrorCategory::Unsupported
    );
    let driver = TtsDriver::try_new(engine, TtsDriverConfig::new()).unwrap();
    assert_eq!(
        TtsSynthesizer::build_voice(&driver, &stereo_reference(), None)
            .unwrap_err()
            .category(),
        BunsenErrorCategory::Unsupported
    );
}
