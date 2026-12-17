//! The engine on the toy model and codec, through the TTS driver.
//!
//! The toy's text table is 48 rows, so its text is read by [`WORDS_TOKENIZER`]:
//! the chat specials and roles as one id each (as the release's tokenizer reads
//! them), every other character as its own id below the specials.

use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::Arc,
};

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
                TtsDriver,
                TtsDriverConfig,
                TtsEngine,
                TtsRequest,
                TtsSamplingOverrides,
                TtsTakeRequest,
                TtsVoiceChoice,
                testing::{
                    AudioMatcher,
                    assert_stream_is_synthesis,
                },
            },
            qwen3_tts::{
                Qwen3TtsConstruct,
                Qwen3TtsModelKind,
                Qwen3TtsTokenizerFiles,
                blocks::Qwen3TtsDecodeConfig,
                driver::Qwen3TtsTakeConfig,
                interop::qwen_tts::*,
                prompt::Qwen3TtsTextPlacement,
                sampler::Qwen3TtsSamplerConfig,
                testing::Qwen3TtsToy,
            },
        },
        support::{
            text::BunsenLanguageTag,
            tokens::testing::ToyTokenizer,
        },
    },
    support::testing::{
        expect_variant,
        guarded_performance_device,
        performance_device,
        testdata,
    },
};

/// The toy's text ids: the chat specials and roles one id each, the
/// generator's (`validation/tools/gen_qwen3_tts_toy_fixtures.py`), any other
/// character `4 + (c mod 30)`.
const WORDS_TOKENIZER: ToyTokenizer = ToyTokenizer::new(4, 30, 48).with_specials(&WORDS);

const WORDS: [(&str, i64); 5] = [
    ("<|im_start|>", 40),
    ("<|im_end|>", 41),
    ("assistant", 42),
    ("user", 44),
    ("\n", 43),
];

/// The toy as a construct: its model and codec, its ids, greedy takes of at
/// most 5 frames, and a rate of 300 Hz (24 samples a frame, 12.5 frames a
/// second, as the release's).
fn construct(
    kind: Qwen3TtsModelKind,
    instruction: bool,
) -> Arc<Qwen3TtsConstruct> {
    let toy = Qwen3TtsToy::load(testdata!("qwen3_tts"), &performance_device());
    let (model_config, model) = toy.model();
    let (codec_config, codec) = toy.codec();
    let ids = toy.prompt_mirror();

    let take = Qwen3TtsTakeConfig::new()
        .with_talker(
            Qwen3TtsSamplerConfig::new()
                .with_sample(false)
                .with_repetition_penalty(1.05),
        )
        .with_code_predictor(Qwen3TtsSamplerConfig::new().with_sample(false))
        .with_max_frames(5);
    let tag = |t: &str| BunsenLanguageTag::parse(t).unwrap();
    Arc::new(Qwen3TtsConstruct {
        model,
        model_config,
        codec,
        codec_config,
        decode: Qwen3TtsDecodeConfig::new(),
        prompt: Qwen3TtsPromptMirror::prompt_config(&ids).expect("the toy's prompt ids"),
        take,
        sample_rate: 300,
        tokenizer: Qwen3TtsTokenizerFiles {
            vocab: PathBuf::new(),
            merges: PathBuf::new(),
            tokenizer_config: PathBuf::new(),
        },
        kind,
        instruction,
        language_tags: BTreeMap::from([
            ("chinese".to_string(), tag("zh")),
            ("english".to_string(), tag("en")),
            ("sichuan_dialect".to_string(), tag("zh")),
        ]),
        policy: Default::default(),
        presets: Default::default(),
    })
}

fn engine(config: Qwen3TtsEngineConfig) -> Qwen3TtsEngine<ToyTokenizer> {
    Qwen3TtsEngine::try_new(
        construct(Qwen3TtsModelKind::CustomVoice, false),
        WORDS_TOKENIZER,
        config,
    )
    .expect("the toy engine")
}

fn take<'a>(
    text: &'a str,
    voice: &'a Qwen3TtsVoice,
    language: Option<&'a str>,
    instruction: Option<&'a str>,
    sampling: &'a TtsSamplingOverrides,
) -> TtsTakeRequest<'a, Qwen3TtsVoice> {
    TtsTakeRequest {
        text,
        voice,
        language,
        instruction,
        seed: None,
        max_seconds: None,
        sampling,
    }
}

/// The capabilities: the tagged languages, the stock speakers (`eric`'s
/// default language its dialect), no designed voices on a `CustomVoice`
/// model, the construct's instruction.
#[test]
#[serial]
fn test_capabilities() {
    let (_device, _memory) = guarded_performance_device();
    let engine = engine(Qwen3TtsEngineConfig::new());
    let capabilities = engine.capabilities();
    let keys: Vec<&str> = capabilities
        .languages
        .iter()
        .map(|l| l.key.as_str())
        .collect();
    assert_eq!(keys, ["chinese", "english", "sichuan_dialect"]);
    assert!(capabilities.stock_voices && !capabilities.described_voices);
    assert!(!capabilities.instruction);
    let voices = TtsEngine::voices(&engine);
    assert_eq!(voices.len(), 2);
    assert_eq!(voices[0].name, "eric");
    assert_eq!(
        voices[0].default_language.as_deref(),
        Some("sichuan_dialect")
    );
    assert_eq!(voices[1].default_language, None);
}

/// The prompt request: the text wrapped as the assistant's turn (the role's
/// ids, the text's, the close's), the instruction as the user's, the
/// speaker's row, the language's row (`auto`: the speaker's dialect, or
/// none), the config's placement.
#[test]
#[serial]
fn test_prompt_request() {
    let (_device, _memory) = guarded_performance_device();
    let engine = engine(Qwen3TtsEngineConfig::new());
    let ryan = engine
        .resolve_voice(&TtsVoiceChoice::Stock("Ryan".into()))
        .unwrap();
    assert_eq!(
        ryan,
        Qwen3TtsVoice::Speaker {
            name: "ryan".into(),
            row: 1045
        },
        "matched without case"
    );
    let none = TtsSamplingOverrides::default();
    let request = engine
        .prompt_request(&take("ab", &ryan, Some("english"), Some("x"), &none))
        .unwrap();
    assert_eq!(
        request.input_ids,
        [40, 42, 43, 4 + 97 % 30, 4 + 98 % 30, 41, 43, 40, 42, 43]
    );
    assert_eq!(
        request.instruct_ids,
        Some(vec![40, 44, 43, 4 + 120 % 30, 41, 43])
    );
    assert_eq!(request.speaker, Some(1045));
    assert_eq!(request.language, Some(34));
    assert_eq!(request.placement, Qwen3TtsTextPlacement::Upfront);

    let auto = engine
        .prompt_request(&take("ab", &ryan, None, None, &none))
        .unwrap();
    assert_eq!(auto.language, None, "ryan speaks no dialect");
    assert_eq!(auto.instruct_ids, None);
    let eric = engine
        .resolve_voice(&TtsVoiceChoice::Stock("eric".into()))
        .unwrap();
    assert_eq!(
        engine
            .prompt_request(&take("ab", &eric, Some("auto"), None, &none))
            .unwrap()
            .language,
        Some(46),
        "eric's dialect"
    );
    assert_eq!(
        engine
            .language_tag(None, &eric)
            .unwrap()
            .unwrap()
            .to_string(),
        "zh"
    );
    assert_eq!(engine.language_tag(None, &ryan).unwrap(), None);
    assert_eq!(
        engine
            .language_tag(Some("English"), &ryan)
            .unwrap()
            .unwrap()
            .to_string(),
        "en"
    );
}

/// A take through the driver: the toy's greedy take of at most 5 frames,
/// rendered at 24 samples a frame; seeded, it repeats; `max_seconds` bounds
/// its frames at 12.5 a second.
#[test]
#[serial]
fn test_synthesize() {
    let (_device, _memory) = guarded_performance_device();
    let driver = qwen3_tts_driver(engine(Qwen3TtsEngineConfig::new())).unwrap();
    let request = TtsRequest::new("hello")
        .with_voice(TtsVoiceChoice::Stock("ryan".into()))
        .with_language("english")
        .with_seed(3);
    let speech = driver.synthesize(&request).unwrap();
    expect_variant!(let [take] = speech.takes.as_slice());
    assert!((1..=5).contains(&take.frames), "{take:?}");
    assert_eq!(speech.sample_rate, 300);
    AudioMatcher::new()
        .samples(take.frames * 24)
        .finite()
        .peak_at_most(1.0)
        .assert(&speech.samples);
    assert_eq!(driver.synthesize(&request).unwrap(), speech, "repeats");

    let short = driver
        .synthesize(&request.clone().with_max_seconds(0.2))
        .unwrap();
    assert!(short.takes[0].frames <= 3, "{:?}", short.takes);
}

/// The stream is the synthesis: the same seeded take, frame for frame,
/// and its samples, under the release's decode and one that cuts the take
/// into chunks of 2 frames with 1 of context, the final frames decoded 1,
/// 2, … or 1 at a time.
#[test]
#[serial]
fn test_stream_is_the_synthesis() {
    let (_device, _memory) = guarded_performance_device();
    let request = TtsRequest::new("hello")
        .with_voice(TtsVoiceChoice::Stock("ryan".into()))
        .with_language("english")
        .with_seed(3);
    for decode in [
        None,
        Some(Qwen3TtsDecodeConfig::new().with_chunk(2).with_context(1)),
    ] {
        let driver =
            qwen3_tts_driver(engine(Qwen3TtsEngineConfig::new().with_decode(decode))).unwrap();
        assert_stream_is_synthesis(&driver, &request, 1e-4);
    }
}

/// Refused: an instruction to a model that takes none (unless stripped), a
/// described voice on a `CustomVoice` model, no voice without a default, a
/// language the model does not have, a min-p.
#[test]
#[serial]
fn test_refusals() {
    let (_device, _memory) = guarded_performance_device();
    let driver = qwen3_tts_driver(engine(Qwen3TtsEngineConfig::new())).unwrap();
    let ryan = || TtsRequest::new("hi").with_voice(TtsVoiceChoice::Stock("ryan".into()));
    let kind = |request: TtsRequest| driver.synthesize(&request).unwrap_err().category();
    assert_eq!(
        kind(ryan().with_instruction("slowly")),
        BunsenErrorCategory::Constraint
    );
    assert_eq!(
        kind(TtsRequest::new("hi").with_voice(TtsVoiceChoice::Described("calm".into()))),
        BunsenErrorCategory::Unsupported
    );
    assert_eq!(kind(TtsRequest::new("hi")), BunsenErrorCategory::Absent);
    assert_eq!(
        kind(ryan().with_language("klingon")),
        BunsenErrorCategory::Absent
    );
    assert_eq!(
        kind(ryan().with_sampling(TtsSamplingOverrides {
            min_p: Some(0.1),
            ..TtsSamplingOverrides::default()
        })),
        BunsenErrorCategory::Unsupported
    );
    let stripping = TtsDriver::try_new(
        engine(Qwen3TtsEngineConfig::new()),
        TtsDriverConfig::new().with_strip_instruction(true),
    )
    .unwrap();
    let speech = stripping
        .synthesize(&ryan().with_instruction("slowly"))
        .unwrap();
    assert_eq!(speech.notes.len(), 1);

    let error = Qwen3TtsEngine::try_new(
        construct(Qwen3TtsModelKind::CustomVoice, false),
        WORDS_TOKENIZER,
        Qwen3TtsEngineConfig::new().with_default_voice(Some("nobody".into())),
    )
    .unwrap_err();
    ErrorMatcher::absent().assert(&error);

    let error = Qwen3TtsEngine::try_new(
        construct(Qwen3TtsModelKind::CustomVoice, false),
        WORDS_TOKENIZER,
        Qwen3TtsEngineConfig::new().with_decode(Some(Qwen3TtsDecodeConfig::new().with_chunk(0))),
    )
    .unwrap_err();
    // a decode chunk of no frames
    ErrorMatcher::constraint().assert(&error);
}

/// A model that takes an instruction gets it.
#[test]
#[serial]
fn test_instruction() {
    let (_device, _memory) = guarded_performance_device();
    let instructed = qwen3_tts_driver(
        Qwen3TtsEngine::try_new(
            construct(Qwen3TtsModelKind::CustomVoice, true),
            WORDS_TOKENIZER,
            Qwen3TtsEngineConfig::new().with_default_voice(Some("ryan".into())),
        )
        .unwrap(),
    )
    .unwrap();
    assert!(instructed.engine().capabilities().instruction);
    instructed
        .synthesize(&TtsRequest::new("hi").with_instruction("slowly"))
        .unwrap();
}

/// A `VoiceDesign` model speaks in a described voice, its description the
/// user's turn and no speaker row.
#[test]
#[serial]
fn test_voice_design() {
    let (_device, _memory) = guarded_performance_device();
    let design = Qwen3TtsEngine::try_new(
        construct(Qwen3TtsModelKind::VoiceDesign, false),
        WORDS_TOKENIZER,
        Qwen3TtsEngineConfig::new(),
    )
    .unwrap();
    assert!(design.capabilities().described_voices);
    let voice = design
        .resolve_voice(&TtsVoiceChoice::Described("ab".into()))
        .unwrap();
    let none = TtsSamplingOverrides::default();
    let request = design
        .prompt_request(&take("hi", &voice, Some("english"), None, &none))
        .unwrap();
    assert_eq!(request.speaker, None);
    assert_eq!(
        request.instruct_ids,
        Some(vec![40, 44, 43, 4 + 97 % 30, 4 + 98 % 30, 41, 43])
    );
    let driver = qwen3_tts_driver(design).unwrap();
    driver
        .synthesize(&TtsRequest::new("hi").with_voice(TtsVoiceChoice::Described("calm".into())))
        .unwrap();
}
