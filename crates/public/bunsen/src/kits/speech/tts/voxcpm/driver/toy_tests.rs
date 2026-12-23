//! The engine on the toy Caramel-2 ([`VoxCpmToy`]), through the TTS driver.
//!
//! The toy speaks at 150 Hz, 12 samples a patch (a patch of 2 latents, the
//! vocoder's hop 6), 12.5 patches a second; its text is read by its
//! word-level `toy.tokenizer.json`. Its text table is 128 rows, so its
//! prompt declares Caramel-2's pause tags at toy ids (110, 111, 112) in
//! place of the release's.

use std::sync::Arc;

use serial_test::serial;

use super::*;
use crate::{
    errors::{
        BunsenErrorCategory,
        testing::ErrorMatcher,
    },
    kits::{
        speech::tts::{
            TtsStop,
            driver::{
                TtsChunkPolicy,
                TtsDriver,
                TtsDriverConfig,
                TtsEngine,
                TtsRequest,
                TtsSamplingOverrides,
                TtsTakeRequest,
                TtsVoiceChoice,
                testing::{
                    AudioMatcher,
                    stream_synthesis_gap,
                },
            },
            voxcpm::{
                VoxCpmConstruct,
                VoxCpmPromptConfig,
                VoxCpmTake,
                VoxCpmTakeConfig,
                VoxCpmTakeRow,
                blocks::VoxCpmModelMeta,
                testing::VoxCpmToy,
            },
        },
        support::tokens::{
            BunsenTokenizer,
            Tokenizer,
        },
    },
    ops::noise::SeededNormalNoise,
    support::testing::{
        expect_variant,
        guarded_performance_device,
        performance_device,
        tensor_to_vec_as,
        testdata,
    },
};

/// The toy's samples a patch.
const SAMPLES_PER_PATCH: usize = 12;

/// The toy's prompt: Caramel-2's layout, its pause tags at toy ids.
fn toy_prompt() -> VoxCpmPromptConfig {
    VoxCpmPromptConfig::new(
        [("<p:200>", 110), ("<p:500>", 111), ("<p:900>", 112)]
            .into_iter()
            .map(|(tag, id)| (tag.to_string(), id))
            .collect(),
    )
}

/// The toy as a construct: its model, vocoder and voices, the toy prompt,
/// the release's take.
fn construct() -> Arc<VoxCpmConstruct> {
    let dir = testdata!("voxcpm");
    let toy = VoxCpmToy::load(&dir, &performance_device());
    Arc::new(VoxCpmConstruct {
        model: toy.model(),
        model_config: toy.model_config(),
        vocoder: toy.vocoder(),
        vocoder_config: toy.vocoder_config(),
        prompt: toy_prompt(),
        take: VoxCpmTakeConfig::new(),
        sample_rate: toy.config.sample_rate,
        voices: toy.voices.clone(),
        tokenizer: dir.join("toy.tokenizer.json"),
    })
}

/// The toy's tokenizer.
fn tokenizer() -> BunsenTokenizer {
    BunsenTokenizer::from_file(&testdata!("voxcpm").join("toy.tokenizer.json"))
        .expect("read the toy tokenizer")
}

/// The toy engine under `config`.
fn engine(config: VoxCpmEngineConfig) -> VoxCpmEngine<BunsenTokenizer> {
    VoxCpmEngine::try_new(construct(), tokenizer(), config).expect("the toy engine")
}

/// A take request of `text` in `voice`, seeded by `seed`, at the engine's
/// sampling.
fn take<'a>(
    text: &'a str,
    voice: &'a VoxCpmSpeaker,
    instruction: Option<&'a str>,
    seed: Option<u64>,
    sampling: &'a TtsSamplingOverrides,
) -> TtsTakeRequest<'a, VoxCpmSpeaker> {
    TtsTakeRequest {
        text,
        voice,
        language: None,
        instruction,
        seed,
        max_seconds: None,
        sampling,
    }
}

/// A row's patches, on the host.
fn host(row: &VoxCpmTakeRow) -> Vec<f32> {
    tensor_to_vec_as::<f32, _>(&row.patches)
}

/// The capabilities: English, the two stock voices (the female the
/// default), an instruction, no cloning, the prompt's tags as its markup;
/// the voices' genders and language; the toy's rate.
#[test]
#[serial]
fn test_capabilities() {
    let (_device, _memory) = guarded_performance_device();
    let engine = engine(VoxCpmEngineConfig::new());
    let capabilities = engine.capabilities();
    let keys: Vec<&str> = capabilities
        .languages
        .iter()
        .map(|l| l.key.as_str())
        .collect();
    assert_eq!(keys, ["en"]);
    assert_eq!(
        capabilities.default_voice.as_deref(),
        Some("caramel-2-female")
    );
    assert!(capabilities.stock_voices && !capabilities.described_voices);
    assert!(capabilities.instruction);
    assert!(capabilities.clone_modes.is_empty());
    assert_eq!(capabilities.markup.tags, ["<p:200>", "<p:500>", "<p:900>"]);
    assert_eq!(capabilities.markup, VoxCpmPromptConfig::caramel().markup());

    let voices = TtsEngine::voices(&engine);
    let described: Vec<(&str, Option<&str>, Option<&str>)> = voices
        .iter()
        .map(|v| {
            (
                v.name.as_str(),
                v.gender.as_deref(),
                v.default_language.as_deref(),
            )
        })
        .collect();
    assert_eq!(
        described,
        [
            ("caramel-2-female", Some("female"), Some("en")),
            ("caramel-2-male", Some("male"), Some("en")),
        ]
    );
    assert_eq!(engine.sample_rate(), 150);
    assert_eq!(engine.patch_rate(), 12.5);
    assert_eq!(engine.take_config().flow.steps, 16);
}

/// Voices and languages: the default voice, a stock one by name, the
/// default language and `en` by key.
#[test]
#[serial]
fn test_resolve() {
    let (_device, _memory) = guarded_performance_device();
    let engine = engine(VoxCpmEngineConfig::new());
    assert_eq!(
        engine.resolve_voice(&TtsVoiceChoice::Default).unwrap(),
        VoxCpmSpeaker::Stock("caramel-2-female".into())
    );
    let male = engine
        .resolve_voice(&TtsVoiceChoice::Stock("caramel-2-male".into()))
        .unwrap();
    assert_eq!(male, VoxCpmSpeaker::Stock("caramel-2-male".into()));
    for language in [None, Some("en")] {
        assert_eq!(
            engine
                .language_tag(language, &male)
                .unwrap()
                .unwrap()
                .to_string(),
            "en"
        );
    }
    let male = VoxCpmEngineConfig::new().with_default_voice("caramel-2-male".into());
    assert_eq!(
        engine_default_voice(male),
        VoxCpmSpeaker::Stock("caramel-2-male".into())
    );
}

/// The default voice of an engine under `config`.
fn engine_default_voice(config: VoxCpmEngineConfig) -> VoxCpmSpeaker {
    engine(config)
        .resolve_voice(&TtsVoiceChoice::Default)
        .unwrap()
}

/// A take is the take of its prompt (the instruction in parentheses before
/// the text, a declared tag its id) over its voice, from the noise of its
/// seed, run to its end; without a seed, the noise of 697.
#[test]
#[serial]
fn test_generate_is_the_seeded_take() {
    let (_device, _memory) = guarded_performance_device();
    let engine = engine(VoxCpmEngineConfig::new());
    let construct = engine.construct();
    let model = &construct.model;
    let none = TtsSamplingOverrides::default();
    let cases = [
        (
            "Hello, this is a toy test of the voice.",
            "caramel-2-female",
            Some("warm, smiling, cheerful tone"),
            Some(5),
        ),
        ("hello <p:500> world.", "caramel-2-male", None, Some(9)),
        ("hello world.", "caramel-2-male", None, None),
    ];
    for (text, name, instruction, seed) in cases {
        let voice = VoxCpmSpeaker::Stock(name.into());
        let row = engine
            .generate(&take(text, &voice, instruction, seed, &none))
            .unwrap();

        let ids = construct
            .prompt
            .ids(&tokenizer(), text, instruction)
            .unwrap();
        assert_eq!(
            ids.contains(&111),
            text.contains("<p:500>"),
            "{text}: the tag's id"
        );
        if let Some(instruction) = instruction {
            assert_eq!(
                tokenizer()
                    .encode(&format!("({instruction}){text}"))
                    .unwrap(),
                ids[1..ids.len() - 1],
                "{text}: the instruction before the text"
            );
        }
        let config = VoxCpmTakeConfig::new();
        let voice = &construct.voices[name];
        let cap = config
            .try_shape(ids.len(), voice.len(), model.max_length())
            .unwrap()
            .cap;
        let noise = SeededNormalNoise::tensor(
            seed.unwrap_or(CARAMEL_DEFAULT_SEED),
            [cap, 1, model.patch_size(), model.feat_dim()],
            &model.local_dit.in_proj.weight.device(),
        );
        let expected = VoxCpmTake::try_start(model, &config, &ids, voice, noise)
            .unwrap()
            .run(model);
        expect_variant!(let [expected] = expected.as_slice());
        assert_eq!(host(&row), host(expected), "{text}");
        assert_eq!(row.stopped, expected.stopped, "{text}");
        let info = engine.take_info(&row);
        assert_eq!(info.frames, row.patches.dims()[0]);
        assert_eq!(info.steps, info.frames);
        assert_eq!(
            info.stop,
            if row.stopped {
                TtsStop::End
            } else {
                TtsStop::Budget
            }
        );
    }
}

/// Through the driver: one take, 12 samples a patch, bounded; a seed
/// repeats its take and another seed makes another; no seed is seed 697;
/// `max_seconds` caps the patches (0.2 s: 3 at 12.5 a second, under the
/// stop rule's minimum of 4, so the cap ends it).
#[test]
#[serial]
fn test_synthesize() {
    let (_device, _memory) = guarded_performance_device();
    let driver = voxcpm_driver(engine(VoxCpmEngineConfig::new())).unwrap();
    let request = TtsRequest::new("Hello, this is a toy test of the voice.").with_seed(3);
    let speech = driver.synthesize(&request).unwrap();
    expect_variant!(let [take] = speech.takes.as_slice());
    assert_eq!(speech.sample_rate, 150);
    AudioMatcher::new()
        .samples(take.frames * SAMPLES_PER_PATCH)
        .finite()
        .peak_at_most(1.0)
        .assert(&speech.samples);
    assert_eq!(driver.synthesize(&request).unwrap(), speech, "repeats");
    assert_ne!(
        driver
            .synthesize(&request.clone().with_seed(4))
            .unwrap()
            .samples,
        speech.samples,
        "another seed, another take"
    );

    let unseeded = TtsRequest::new("hello world.");
    assert_eq!(
        driver.synthesize(&unseeded).unwrap(),
        driver
            .synthesize(&unseeded.clone().with_seed(CARAMEL_DEFAULT_SEED))
            .unwrap(),
        "no seed is the release's"
    );

    let short = driver
        .synthesize(&request.clone().with_max_seconds(0.2))
        .unwrap();
    expect_variant!(let [take] = short.takes.as_slice());
    assert_eq!((take.frames, take.stop), (3, TtsStop::Budget));
    assert_eq!(short.samples.len(), 3 * SAMPLES_PER_PATCH);
}

/// The instruction and the tags through the driver: the instruction is
/// spoken in, not refused; a declared tag passes the text stage and the
/// split whole, and is read as its id.
#[test]
#[serial]
fn test_instruction_and_tags() {
    let (_device, _memory) = guarded_performance_device();
    let driver = voxcpm_driver(engine(VoxCpmEngineConfig::new())).unwrap();
    let text = "hello <p:500> world.";
    assert_eq!(driver.takes(text), [text]);
    let request = TtsRequest::new(text).with_seed(2);
    let tagged = driver.synthesize(&request).unwrap();
    let untagged = driver
        .synthesize(&TtsRequest::new("hello world.").with_seed(2))
        .unwrap();
    assert_ne!(tagged.samples, untagged.samples, "the tag is read");
    let toned = driver
        .synthesize(&request.clone().with_instruction("warm tone"))
        .unwrap();
    assert!(toned.notes.is_empty());
    assert_ne!(toned.samples, tagged.samples, "the instruction is read");
}

/// The most a streamed sample may stray from the synthesis' on the toy:
/// about twice the largest gap measured, `3.66e-6` on wgpu f32 (`2.62e-6` on
/// the CPU), over every case of [`test_stream_is_the_synthesis`]. The
/// vocoder's stream is its whole decode to rounding, as caramel.py's own is
/// (within `1.9e-6` on the toy's take B).
const STREAM_ABS: f32 = 8e-6;

/// The chunk policies the toy streams under: the driver's default (1, 2, 4,
/// …), a patch a decode, the release's ([`CARAMEL_STREAM_CHUNKS`], 2 a
/// decode), and 2 then 3.
fn chunk_policies() -> [TtsChunkPolicy; 4] {
    [
        TtsChunkPolicy::new(),
        TtsChunkPolicy::new().with_max(1),
        CARAMEL_STREAM_CHUNKS,
        TtsChunkPolicy::new().with_first(2).with_max(3),
    ]
}

/// The stream is the synthesis: the same takes, and their samples within
/// [`STREAM_ABS`], under every policy of [`chunk_policies`]. The driver
/// splits at 16 characters: three seeded takes and the gaps between them
/// (one ended by its stop, two by their caps); two unseeded takes; and four
/// takes each capped at 3 patches by `max_seconds` (so a 2-patch policy's
/// last decode is a single patch).
#[test]
#[serial]
fn test_stream_is_the_synthesis() {
    let (_device, _memory) = guarded_performance_device();
    let driver = TtsDriver::try_new(
        engine(VoxCpmEngineConfig::new()),
        TtsDriverConfig::new().with_max_take_chars(16),
    )
    .unwrap();
    let requests = [
        TtsRequest::new("hello world. this is a toy test.").with_seed(1),
        TtsRequest::new("hello <p:500> world."),
        TtsRequest::new("Hello, this is a toy test of the voice.")
            .with_seed(3)
            .with_max_seconds(0.2),
    ];
    let mut worst = 0.0f32;
    for (request, takes) in requests.iter().zip([3, 2, 4]) {
        let whole = driver.synthesize(request).unwrap();
        assert_eq!(whole.takes.len(), takes, "{:?}", request.text);
        for chunks in chunk_policies() {
            let gap = stream_synthesis_gap(&driver, request, chunks, &whole);
            eprintln!(
                "{:?} {chunks:?}: {:?}, gap {gap:.3e}",
                request.text, whole.takes
            );
            worst = worst.max(gap);
        }
    }
    eprintln!("worst gap {worst:.3e}");
    let capped = driver.synthesize(&requests[2]).unwrap();
    assert!(
        capped
            .takes
            .iter()
            .all(|t| (t.frames, t.stop) == (3, TtsStop::Budget))
    );
    assert!(worst <= STREAM_ABS, "streamed against whole: {worst:.3e}");
}

/// The take's stream, step by step: a patch a step, every step but the last
/// with no end; under the release's chunks, 2 patches' samples at every
/// second step and the rest at the last; under the default chunks, the
/// first patch's samples at the first step. The take is `generate`'s.
#[test]
#[serial]
fn test_stream_steps() {
    let (_device, _memory) = guarded_performance_device();
    let engine = engine(VoxCpmEngineConfig::new());
    let voice = VoxCpmSpeaker::Stock("caramel-2-female".into());
    let none = TtsSamplingOverrides::default();
    let request = take("hello world.", &voice, None, Some(1), &none);
    let row = engine.generate(&request).unwrap();
    let info = engine.take_info(&row);
    let patches = info.frames;
    assert!(patches >= 4, "{info:?}");

    let mut stream = engine
        .start_stream(&request, CARAMEL_STREAM_CHUNKS)
        .unwrap();
    let mut decoded = 0;
    for step in 1..=patches {
        let out = stream.step().unwrap();
        let expected = if step == patches {
            patches - decoded
        } else if step % 2 == 0 {
            2
        } else {
            0
        };
        decoded += expected;
        assert_eq!(
            out.samples.len(),
            expected * SAMPLES_PER_PATCH,
            "step {step} of {patches}"
        );
        assert_eq!(
            out.end.as_ref(),
            (step == patches).then_some(&info),
            "step {step}"
        );
    }

    let mut stream = engine
        .start_stream(&request, TtsChunkPolicy::new())
        .unwrap();
    let first = stream.step().unwrap();
    assert_eq!(first.samples.len(), SAMPLES_PER_PATCH);
    assert_eq!(first.end, None);
}

/// Refused: each sampling override, a described voice, a voice or a
/// language the model does not have; an engine of a default voice it does
/// not have, of no languages, or of a language that is not a tag.
#[test]
#[serial]
fn test_refusals() {
    let (_device, _memory) = guarded_performance_device();
    let driver = voxcpm_driver(engine(VoxCpmEngineConfig::new())).unwrap();
    let kind = |request: TtsRequest| driver.synthesize(&request).unwrap_err().category();
    let hi = || TtsRequest::new("hello");
    let overrides = [
        TtsSamplingOverrides {
            temperature: Some(0.7),
            ..Default::default()
        },
        TtsSamplingOverrides {
            top_k: Some(5),
            ..Default::default()
        },
        TtsSamplingOverrides {
            top_p: Some(0.9),
            ..Default::default()
        },
        TtsSamplingOverrides {
            min_p: Some(0.1),
            ..Default::default()
        },
        TtsSamplingOverrides {
            repetition_penalty: Some(1.1),
            ..Default::default()
        },
    ];
    for sampling in overrides {
        assert_eq!(
            kind(hi().with_sampling(sampling.clone())),
            BunsenErrorCategory::Unsupported,
            "{sampling:?}"
        );
    }
    assert_eq!(
        kind(hi().with_voice(TtsVoiceChoice::Described("calm".into()))),
        BunsenErrorCategory::Unsupported
    );
    assert_eq!(
        kind(hi().with_voice(TtsVoiceChoice::Stock("nobody".into()))),
        BunsenErrorCategory::Absent
    );
    assert_eq!(kind(hi().with_language("fr")), BunsenErrorCategory::Absent);

    let error = VoxCpmEngine::try_new(
        construct(),
        tokenizer(),
        VoxCpmEngineConfig::new().with_default_voice("nobody".into()),
    )
    .unwrap_err();
    ErrorMatcher::absent()
        .message_contains("caramel-2-male")
        .assert(&error);
    let error = VoxCpmEngine::try_new(
        construct(),
        tokenizer(),
        VoxCpmEngineConfig::new().with_languages(Vec::new()),
    )
    .unwrap_err();
    ErrorMatcher::constraint().assert(&error);
}
