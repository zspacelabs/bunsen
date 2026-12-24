//! The TTS driver over Caramel-2, judged by speech recognition: the
//! release's sample prompts in both voices, each at its tone, transcribed by
//! Whisper.
//!
//! A take's noise is bunsen's own for its seed (the release's MLX draws are
//! not reproduced), so a take matches the release's in distribution, never
//! sample for sample: this holds the raw first attempt (`best_of = 1`, set
//! here over the release's 4: [`raw_take`]; the release's seed 697) to what
//! a take must be. It ends on the stop head,
//! within a plausible length, its samples bounded; and what it says is
//! understood: Whisper (`openai/base`, English, f32) transcribes the takes
//! within [`ROUND_TRIP_WER`], pooled over both voices ([`round_trip`]). Each
//! take's length and RMS are printed, a check that needs no listening.
//!
//! The texts are the release's web page's examples (`web.py`'s `SAMPLES`):
//! each with its tone, three with a pause tag, which the driver passes to
//! the prompt whole and the transcript is not held to (the words are).
//!
//! The stream twin ([`stream_gaps`]): a take streamed a patch a step, its
//! patches decoded through the vocoder's stream as a chunk policy groups
//! them, is the synthesis: the same take, and its samples within
//! [`STREAM_SAMPLE`]. At the release's take under the driver's default
//! chunks, and at the release's stream (caramel.py's `stream`: 7 flow steps,
//! 2 patches a decode).

use bunsen::{
    kits::{
        speech::{
            asr::{
                driver::{
                    AsrStreamDriver,
                    EmissionPolicy,
                    LevelPolicy,
                    StreamClock,
                    TranscriptEvent,
                },
                whisper::{
                    driver::WhisperEngineConfig,
                    pretrained::default_whisper_factory,
                },
            },
            support::testing::{
                RoundTripCase,
                RoundTripReport,
                tts_asr_round_trip,
            },
            tts::{
                TtsStop,
                driver::{
                    TtsChunkPolicy,
                    TtsRequest,
                    TtsTakeInfo,
                    TtsVoiceChoice,
                    testing::stream_synthesis_gap,
                },
                voxcpm::{
                    CARAMEL_VOICES,
                    driver::{
                        CARAMEL_STREAM_CHUNKS,
                        VoxCpmEngine,
                        VoxCpmEngineConfig,
                        voxcpm_driver,
                    },
                },
            },
        },
        support::text::InlineMarkupSpan,
    },
    support::testing::NamedBound,
};

use super::*;

/// The release's sample prompts (`web.py`'s `SAMPLES`): name, tone and
/// text.
pub const SAMPLES: [(&str, &str, &str); 6] = [
    (
        "checkin",
        "normal",
        "Hey, have you got a minute? I was, um, just about to put the kettle on, and I missed \
         hearing your voice.",
    ),
    (
        "goodnews",
        "excited",
        "Wait, hold on... you got the apartment? The one with the little balcony? Oh, I'm so \
         happy for you!",
    ),
    (
        "honest",
        "normal",
        "Do I miss you? <p:500> Yeah... I... I do. Especially on Sundays. Do you ever reach for \
         your phone without thinking?",
    ),
    (
        "thinking",
        "thinking",
        "Okay, look, um... <p:500> let me think about that for a second. I... I think you should \
         take the offer, honestly.",
    ),
    (
        "serious",
        "serious",
        "Listen to me. <p:500> Don't rush this decision. Take tonight to sleep on it, and call \
         me in the morning.",
    ),
    (
        "shout",
        "shout",
        "Hey! Over here! <p:200> Stay right there, I'm crossing the street!",
    ),
];

/// The pooled word error rate the round trip holds to, over both voices'
/// takes of [`SAMPLES`] (220 words).
///
/// Measured: 0.086 on wgpu f32 and 0.086 on CUDA with the model in bf16
/// (19 word errors each, derived; the female voice 0.036 and 0.064, the male
/// 0.136 and 0.109). Most errors are the texts' disfluencies, which Whisper
/// writes down cleaned up (`um`, `I... I`); the rest are words the male
/// voice drops or slurs (the opening of `honest`, `shout`'s `Hey!`).
pub const ROUND_TRIP_WER: NamedBound = NamedBound::new("round trip WER", 0.15);

/// One take of the round trip.
#[derive(Clone, Debug)]
pub struct DriverTake {
    /// The voice.
    pub voice: &'static str,

    /// The sample's name.
    pub sample: &'static str,

    /// What the take was.
    pub info: TtsTakeInfo,

    /// Its RMS.
    pub rms: f64,

    /// Its largest magnitude.
    pub peak: f32,

    /// Its round trip: the words spoken (the tags dropped), what Whisper
    /// heard, the length.
    pub case: RoundTripCase,
}

/// Whisper (`openai/base`, English, f32) on `device`, as a round trip's
/// transcriber: 16 kHz mono samples to their committed text.
pub fn english_whisper(
    device: &Device
) -> impl FnMut(&[f32]) -> bunsen::errors::BunsenResult<String> {
    let whisper = default_whisper_factory()
        .load_construct(
            "openai/base",
            &weights_cache(),
            device,
            LoadPolicy::min_precision(FloatDType::F32),
        )
        .unwrap();
    let asr = WhisperEngineConfig::new()
        .with_language(Some("en".to_string()))
        .try_init(whisper, device)
        .and_then(|engine| AsrStreamDriver::try_new(engine, EmissionPolicy::offline()))
        .unwrap();
    move |samples| {
        let mut ctx = asr.try_new_context(StreamClock::uniform(16_000), LevelPolicy::Running)?;
        let mut events = ctx.write_read(samples)?;
        events.extend(ctx.end_read()?);
        Ok(events
            .into_iter()
            .filter_map(|e| match e {
                TranscriptEvent::Committed(s) => s.text,
                TranscriptEvent::Draft(_) => None,
            })
            .collect::<Vec<_>>()
            .join(" "))
    }
}

/// `construct`'s take at `best_of = 1`: the raw first attempt, which the
/// checks hold (the release's best-of-N chooses among such takes).
pub fn raw_take(construct: &VoxCpmConstruct) -> VoxCpmTakeConfig {
    construct.take.clone().with_best_of(1)
}

/// Every sample of [`SAMPLES`] in each of Caramel-2's voices
/// ([`CARAMEL_VOICES`]), through `construct`'s driver at the release's
/// settings but its first candidate alone ([`raw_take`]; unseeded: seed
/// 697), each at its tone, transcribed by [`english_whisper`] on `device`.
pub fn round_trip(
    construct: Arc<VoxCpmConstruct>,
    device: &Device,
) -> Vec<DriverTake> {
    let tokenizer = BunsenTokenizer::from_file(&construct.tokenizer).expect("the tokenizer");
    let markup = construct.prompt.markup();
    let config = VoxCpmEngineConfig::new().with_take(Some(raw_take(&construct)));
    let engine = VoxCpmEngine::try_new(construct, tokenizer, config).expect("the engine");
    let driver = voxcpm_driver(engine).expect("the driver");
    let mut transcribe = english_whisper(device);
    let mut takes = Vec::new();
    for (voice, _) in CARAMEL_VOICES {
        for (sample, tone, text) in SAMPLES {
            let mut request =
                TtsRequest::new(text).with_voice(TtsVoiceChoice::Stock(voice.to_string()));
            let instruction = caramel_tone(tone).expect("a release tone");
            if !instruction.is_empty() {
                request = request.with_instruction(instruction);
            }
            let speech = driver.synthesize(&request).expect("the take");
            let [info] = speech.takes.as_slice() else {
                panic!("{voice} {sample}: one take, not {:?}", speech.takes);
            };
            let samples = &speech.samples;
            let rms = (samples.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>()
                / samples.len() as f64)
                .sqrt();
            let peak = samples.iter().fold(0f32, |m, x| m.max(x.abs()));
            let words: Vec<&str> = markup
                .split(text)
                .into_iter()
                .filter_map(|span| match span {
                    InlineMarkupSpan::Text(words) => Some(words),
                    InlineMarkupSpan::Tag(_) => None,
                })
                .collect();
            let report = tts_asr_round_trip(
                &[&words.join(" ")],
                |_| Ok((samples.clone(), speech.sample_rate as usize)),
                16_000,
                &mut transcribe,
            )
            .expect("the round trip");
            let case = report.cases.into_iter().next().expect("one case");
            eprintln!(
                "{voice} {sample} ({tone}): {} patches, {:?}, {:.2} s, rms {rms:.4}, peak \
                 {peak:.3}, WER {:.3}: {:?} heard as {:?}",
                info.frames,
                info.stop,
                case.seconds,
                case.word_error_rate(),
                case.text,
                case.transcript
            );
            takes.push(DriverTake {
                voice,
                sample,
                info: info.clone(),
                rms,
                peak,
                case,
            });
        }
    }
    takes
}

/// The round trip's takes, checked: each ends on the stop head, between one
/// and twenty seconds long, bounded and not silent; the pooled word error
/// rate (each voice's printed) within [`ROUND_TRIP_WER`].
pub fn check_round_trip(
    takes: &[DriverTake],
    device: &Device,
) {
    let pooled = |voice: Option<&str>| {
        RoundTripReport {
            cases: takes
                .iter()
                .filter(|t| voice.is_none_or(|v| t.voice == v))
                .map(|t| t.case.clone())
                .collect(),
        }
        .word_error_rate()
    };
    for (voice, _) in CARAMEL_VOICES {
        eprintln!("{voice}: pooled WER {:.4}", pooled(Some(voice)));
    }
    let wer = pooled(None);
    eprintln!("both voices: pooled WER {wer:.4}");
    for take in takes {
        let what = format!("{} {}", take.voice, take.sample);
        assert_eq!(take.info.stop, TtsStop::End, "{what}: ended by its stop");
        assert!(
            (1.0..20.0).contains(&take.case.seconds),
            "{what}: {} s",
            take.case.seconds
        );
        assert!(take.peak <= 1.0, "{what}: peak {}", take.peak);
        assert!(take.rms > 1e-3, "{what}: rms {}", take.rms);
    }
    ROUND_TRIP_WER.assert_holds("pooled over both voices", wer, device);
}

/// The most a streamed sample may stray from the synthesis': about twice
/// the largest gap measured over [`stream_cases`], `9.6e-7` on CUDA with the
/// model in bf16 (`6.7e-7` on wgpu f32). The takes are the same patch for
/// patch; the vocoder (f32 on both) decodes a stream to rounding, as
/// caramel.py's own stream differs from its whole decode by about `1e-6`.
pub const STREAM_SAMPLE: NamedBound = NamedBound::new("stream sample", 2e-6);

/// The stream twin's cases: what each is, its voice, its take's flow steps,
/// and its chunk policy. The release's take (16 steps) under the driver's
/// default chunks (1, 2, 4, 8, then 15 patches a decode); the release's
/// stream (caramel.py's `stream`: 7 steps, [`CARAMEL_STREAM_CHUNKS`]).
pub fn stream_cases() -> [(&'static str, &'static str, usize, TtsChunkPolicy); 2] {
    [
        (
            "release take, default chunks",
            "caramel-2-female",
            16,
            TtsChunkPolicy::new(),
        ),
        (
            "release stream, 2-patch chunks",
            "caramel-2-male",
            7,
            CARAMEL_STREAM_CHUNKS,
        ),
    ]
}

/// The stream twin on `construct`: [`SAMPLES`]' `serious` (a pause tag
/// within), untoned and unseeded (seed 697), under each of
/// [`stream_cases`]: streamed, then held to the synthesis (the same take, by
/// [`stream_synthesis_gap`]). Returns each case's largest sample gap.
pub fn stream_gaps(construct: Arc<VoxCpmConstruct>) -> Vec<(&'static str, f32)> {
    let (_, _, text) = SAMPLES[4];
    let mut gaps = Vec::new();
    for (what, voice, steps, chunks) in stream_cases() {
        let mut take = raw_take(&construct);
        take.flow.steps = steps;
        let tokenizer = BunsenTokenizer::from_file(&construct.tokenizer).expect("the tokenizer");
        let engine = VoxCpmEngine::try_new(
            construct.clone(),
            tokenizer,
            VoxCpmEngineConfig::new().with_take(Some(take)),
        )
        .expect("the engine");
        let driver = voxcpm_driver(engine).expect("the driver");
        let request = TtsRequest::new(text).with_voice(TtsVoiceChoice::Stock(voice.to_string()));
        let whole = driver.synthesize(&request).expect("the synthesis");
        let gap = stream_synthesis_gap(&driver, &request, chunks, &whole);
        eprintln!(
            "{what} ({voice}, {steps} steps, {chunks:?}): {:?}, {:.2} s, gap {gap:.3e}",
            whole.takes,
            whole.samples.len() as f64 / f64::from(whole.sample_rate)
        );
        gaps.push((what, gap));
    }
    gaps
}

/// Each stream twin's gap within [`STREAM_SAMPLE`].
pub fn check_stream(
    gaps: &[(&'static str, f32)],
    device: &Device,
) {
    for (what, gap) in gaps {
        STREAM_SAMPLE.assert_holds(what, f64::from(*gap), device);
    }
}

#[cfg(test)]
mod caramel_2 {
    use bunsen::support::testing::guarded_performance_device;
    use serial_test::serial;

    use super::*;

    /// [`SAMPLES`] in both voices, in f32, transcribed by Whisper: within
    /// [`ROUND_TRIP_WER`], pooled.
    #[test]
    #[serial]
    fn round_trip() {
        let (device, _memory) = guarded_performance_device();
        let takes = super::round_trip(load_construct(&device), &device);
        check_round_trip(&takes, &device);
    }

    /// The stream twin in f32: each of [`stream_cases`] streamed is the
    /// synthesis, within [`STREAM_SAMPLE`].
    #[test]
    #[serial]
    fn stream() {
        let (device, _memory) = guarded_performance_device();
        let gaps = stream_gaps(load_construct(&device));
        check_stream(&gaps, &device);
    }
}
