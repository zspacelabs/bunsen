//! bunsen's greedy take against `qwen_tts`' own, code for code.

use bunsen::kits::speech::tts::{
    TtsStop,
    driver::{
        TtsEngine,
        TtsSamplingOverrides,
        TtsTakeRequest,
        TtsVoiceChoice,
    },
    qwen3_tts::{
        driver::{
            Qwen3TtsEngine,
            Qwen3TtsEngineConfig,
            Qwen3TtsTakeConfig,
        },
        prompt::{
            Qwen3TtsPromptRows,
            Qwen3TtsTextPlacement,
        },
        sampler::Qwen3TtsSamplerConfig,
    },
};

use super::*;
use crate::qwen3_tts::qwen3_tts::{
    fixtures::{
        CODE_GROUPS,
        FRAMES,
        REFERENCE,
        REQUESTS,
    },
    logits::NEAR_TIE,
};

/// The first code of `name`'s reference take, in frame order (each frame's
/// codebook 0, then 1 to 15), whose reference margin is under `near_tie`:
/// where two implementations may first part. The frames' count of codes if
/// there is none.
///
/// The margins are the raw logits' (`talker.margin`, `predictor.margin`),
/// before the talker's repetition penalty: a penalty that narrows a margin
/// can only make a take part before this code, a failure, never hide one.
fn first_near_tie(
    reference: &FixtureFile,
    name: &str,
    near_tie: f32,
) -> usize {
    let talker = reference.floats(&format!("{name}.talker.margin"));
    let predictor = reference.floats(&format!("{name}.predictor.margin"));
    let groups = CODE_GROUPS - 1;
    (0..FRAMES * CODE_GROUPS)
        .find(|&i| {
            let (frame, code) = (i / CODE_GROUPS, i % CODE_GROUPS);
            let margin = if code == 0 {
                talker[frame]
            } else {
                predictor[frame * groups + code - 1]
            };
            margin < near_tie
        })
        .unwrap_or(FRAMES * CODE_GROUPS)
}

mod qwen3_tts_12hz_0_6b_customvoice {
    use bunsen::support::testing::guarded_performance_device;
    use serial_test::serial;

    use super::*;

    /// Every request's greedy take (the release's repetition penalty, the
    /// argmax for both samplers) is upstream's: its frames, code for code, up
    /// to the reference's first near tie on the backend ([`NEAR_TIE`],
    /// [`first_near_tie`]), past which two implementations may part. On a
    /// backend that holds the whole take, it is upstream's throughout.
    /// The TTS engine lays out each request's prompt as upstream does: its
    /// chat-wrapped ids, speaker and language rows, and placement.
    #[test]
    #[serial]
    fn take() {
        let (device, _memory) = guarded_performance_device();
        let construct = load_construct(&device);
        let reference = FixtureFile::load(REFERENCE);
        let greedy = Qwen3TtsTakeConfig::new()
            .with_talker(
                Qwen3TtsSamplerConfig::new()
                    .with_sample(false)
                    .with_repetition_penalty(1.05),
            )
            .with_code_predictor(Qwen3TtsSamplerConfig::new().with_sample(false))
            .with_max_frames(FRAMES);
        for name in REQUESTS {
            let request = reference_request(&construct.prompt, &reference, name);
            let facts = reference.request(name);
            let placement = if facts.non_streaming {
                Qwen3TtsTextPlacement::Upfront
            } else {
                Qwen3TtsTextPlacement::Interleaved
            };
            let engine = Qwen3TtsEngine::try_new(
                construct.clone(),
                construct.tokenizer.load().expect("the release's tokenizer"),
                Qwen3TtsEngineConfig::new().with_placement(placement),
            )
            .expect("the engine");
            let voice = engine
                .resolve_voice(&TtsVoiceChoice::Stock(facts.speaker.clone()))
                .expect("a stock voice");
            let sampling = TtsSamplingOverrides::default();
            let engine_request = engine
                .prompt_request(&TtsTakeRequest {
                    text: &facts.text,
                    voice: &voice,
                    language: Some(&facts.language),
                    instruction: None,
                    seed: None,
                    max_seconds: None,
                    sampling: &sampling,
                })
                .expect("the engine's prompt request");
            assert_eq!(engine_request, request, "{name}: the engine's prompt");
            let prompt = Qwen3TtsPromptRows::build(&construct.prompt, &request)
                .expect("the rows")
                .embed(&construct.model.talker, &device);
            let take = construct
                .model
                .generate_codes(&prompt, &construct.prompt, &greedy);
            let expected = reference_codes(&reference, name);
            let ours: Vec<u32> = take.frames.iter().flatten().copied().collect();
            let theirs: Vec<u32> = expected.iter().flatten().copied().collect();
            let agree = ours.iter().zip(&theirs).filter(|(a, b)| a == b).count();
            let parted = ours
                .iter()
                .zip(&theirs)
                .position(|(a, b)| a != b)
                .or((ours.len() != theirs.len()).then(|| ours.len().min(theirs.len())));
            let tie = first_near_tie(&reference, name, NEAR_TIE.on(&device) as f32);
            eprintln!(
                "{name}: {agree}/{} codes agree; parted at {parted:?}, first near tie at {tie}",
                FRAMES * CODE_GROUPS
            );
            match parted {
                None => assert_eq!(take.stop, TtsStop::Budget, "{name}"),
                Some(at) => assert!(
                    at >= tie,
                    "{name}: code {at} (frame {}) parts from the reference before its first near \
                     tie, code {tie}",
                    at / CODE_GROUPS
                ),
            }
        }
    }
}
