//! The TTS driver over each Caramel row, judged by speech recognition: the
//! release's sample prompts in each voice, each at its tone, transcribed by
//! Whisper ([`RoundTripPlan`]: Caramel-2's and its Hindi + Marathi
//! fine-tune's in English, Caramel-2 TR's own in Turkish).
//!
//! A take's noise is bunsen's own for its seed (the release's MLX draws are
//! not reproduced), so a take matches the release's in distribution, never
//! sample for sample: this holds the raw first attempt (`best_of = 1`, set
//! here over the release's 4: [`raw_take`]; the release's seed 697) to what
//! a take must be. It ends on the stop head,
//! within a plausible length, its samples bounded; and what it says is
//! understood: Whisper (`openai/base`, f32) transcribes the takes within
//! the row's bound, pooled over its voices ([`round_trip`]). Each
//! take's length and RMS are printed, a check that needs no listening.
//!
//! The texts are the release's web page's examples (`web.py`'s `SAMPLES`;
//! Caramel-2 TR's, its card's, [`TR_SAMPLES`]): each with its tone, some
//! with a pause tag, which the driver passes to the prompt whole and the
//! transcript is not held to (the words are).
//!
//! The stream twin ([`stream_gaps`], on Caramel-2): a take streamed a patch
//! a step, its patches decoded through the vocoder's stream as a chunk
//! policy groups them, is the synthesis: the same take, and its samples within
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
                voxcpm::driver::{
                    CARAMEL_STREAM_CHUNKS,
                    VoxCpmEngine,
                    voxcpm_driver,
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

/// Caramel-2 TR's release samples (its card's), each with its voice and
/// tone: name, voice, tone and text. Its sample of numbers and dates is left
/// out, as the release's Turkish normalizer spells those out before
/// synthesis and bunsen speaks the text as typed.
pub const TR_SAMPLES: [(&str, &str, &str, &str); 6] = [
    (
        "conversational",
        "caramel-2-tr-female-2",
        "normal",
        "Merhaba, bugün nasılsın? Uzun zamandır görüşemedik, biraz sohbet edelim mi?",
    ),
    (
        "conversational_male",
        "caramel-2-tr-male",
        "normal",
        "İstanbul'da trafik bugün yine çok yoğun, o yüzden toplantıya on dakika geç kalabilirim.",
    ),
    (
        "narrator",
        "caramel-2-tr-narrator",
        "normal",
        "Hafta sonu hava güneşli olacakmış, sahilde yürüyüş yapmak harika olur.",
    ),
    (
        "pause_hesitation",
        "caramel-2-tr-assistant-m",
        "normal",
        "Bir saniye, <p:500> şimdi hatırladım! Şey... anahtarları mutfak masasının üstünde \
         bırakmışım.",
    ),
    (
        "happy",
        "caramel-2-tr-female-2",
        "happy",
        "Harika bir haber bu! Senin adına gerçekten çok sevindim, bunu sonuna kadar hak ettin!",
    ),
    (
        "serious",
        "caramel-2-tr-male",
        "serious",
        "Bu kararın uzun vadeli sonuçlarını dikkatle değerlendirmemiz gerekiyor, acele edemeyiz.",
    ),
];

/// The pooled word error rate an English round trip holds to, over a row's
/// voices' takes of [`SAMPLES`] (220 words for two voices).
///
/// Measured on Caramel-2: 0.086 on wgpu f32 and 0.086 on CUDA with the
/// model in bf16 (19 word errors each, derived; the female voice 0.036 and
/// 0.064, the male 0.136 and 0.109). Most errors are the texts'
/// disfluencies, which Whisper writes down cleaned up (`um`, `I... I`); the
/// rest are words the male voice drops or slurs (the opening of `honest`,
/// `shout`'s `Hey!`). Caramel-2 Hindi + Marathi in English: 0.041 on wgpu
/// f32 (9 word errors, derived; the female voice 0.036, the male 0.045),
/// the same kind of errors, and within Caramel-2's on CUDA in bf16.
pub const ROUND_TRIP_WER: NamedBound = NamedBound::new("round trip WER", 0.15);

/// The pooled word error rate Caramel-2 TR's Turkish round trip holds to,
/// over [`TR_SAMPLES`] (67 words), transcribed by the same Whisper
/// (`openai/base`) in Turkish.
///
/// Measured: 0.045 on wgpu f32 and on CUDA with the model in bf16 (3 word
/// errors, derived; on wgpu the narrator's `yürüyüş` heard as `yürü iş`,
/// the assistant's `anahtarları` as `anahtarların`, the female and male
/// voices' takes exact).
pub const TR_ROUND_TRIP_WER: NamedBound = NamedBound::new("turkish round trip WER", 0.15);

/// A row's round trip ([`round_trip`]): the language Whisper hears its
/// takes in, and its cases, each a voice, a sample's name, its tone and its
/// text.
///
/// Caramel-2 and its Hindi + Marathi fine-tune speak [`SAMPLES`] in each of
/// their two voices, in English ([`ROUND_TRIP_WER`]); Caramel-2 TR speaks
/// [`TR_SAMPLES`], each in its card's voice, in Turkish
/// ([`TR_ROUND_TRIP_WER`]). The Hindi + Marathi fine-tune's Hindi and
/// Marathi are not transcribed: Whisper `openai/base`, the round trip's
/// transcriber, is weak in both (Marathi most), so a word error rate there
/// would judge the transcriber more than the take; its takes in those
/// languages are held to caramel.py's step by step (`take`).
#[derive(Clone, Debug)]
pub struct RoundTripPlan {
    /// The language Whisper transcribes in.
    pub language: &'static str,

    /// The word error rate the takes hold to, pooled.
    pub bound: NamedBound,

    /// The cases: voice, sample, tone, text.
    pub cases: Vec<(&'static str, &'static str, &'static str, &'static str)>,
}

impl RoundTripPlan {
    /// The round trip of `row`, one of [`ROWS`].
    pub fn of(row: &str) -> Self {
        if row_voices(row).contains(&TR_SAMPLES[0].1) {
            return Self {
                language: "tr",
                bound: TR_ROUND_TRIP_WER,
                cases: TR_SAMPLES
                    .iter()
                    .map(|&(sample, voice, tone, text)| (voice, sample, tone, text))
                    .collect(),
            };
        }
        Self {
            language: "en",
            bound: ROUND_TRIP_WER,
            cases: row_voices(row)
                .iter()
                .flat_map(|voice| {
                    SAMPLES
                        .iter()
                        .map(move |&(sample, tone, text)| (*voice, sample, tone, text))
                })
                .collect(),
        }
    }
}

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

/// Whisper (`openai/base`, f32) on `device`, transcribing in `language`,
/// as a round trip's transcriber: 16 kHz mono samples to their committed
/// text.
pub fn whisper(
    device: &Device,
    language: &str,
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
        .with_language(Some(language.to_string()))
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

/// Every case of `row`'s [`RoundTripPlan`], through `construct`'s driver
/// at the release's settings (its
/// [`engine_config`](VoxCpmConstruct::engine_config)) but its first
/// candidate alone ([`raw_take`]; unseeded: seed 697), each at its tone,
/// transcribed by [`whisper`] in the plan's language on `device`.
pub fn round_trip(
    row: &str,
    construct: Arc<VoxCpmConstruct>,
    device: &Device,
) -> Vec<DriverTake> {
    let plan = RoundTripPlan::of(row);
    let tokenizer = BunsenTokenizer::from_file(&construct.tokenizer).expect("the tokenizer");
    let markup = construct.prompt.markup();
    let config = construct
        .engine_config()
        .with_take(Some(raw_take(&construct)));
    let engine = VoxCpmEngine::try_new(construct, tokenizer, config).expect("the engine");
    let driver = voxcpm_driver(engine).expect("the driver");
    let mut transcribe = whisper(device, plan.language);
    let mut takes = Vec::new();
    for (voice, sample, tone, text) in plan.cases {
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
    takes
}

/// The round trip's takes of `row`, checked: each ends on the stop head,
/// between one and twenty seconds long, bounded and not silent; the pooled
/// word error rate (each voice's printed) within the row's
/// [`RoundTripPlan`]'s bound.
pub fn check_round_trip(
    row: &str,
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
    for voice in row_voices(row) {
        eprintln!("{row} {voice}: pooled WER {:.4}", pooled(Some(voice)));
    }
    let wer = pooled(None);
    eprintln!("{row}, every voice: pooled WER {wer:.4}");
    for take in takes {
        let what = format!("{row} {} {}", take.voice, take.sample);
        assert_eq!(take.info.stop, TtsStop::End, "{what}: ended by its stop");
        assert!(
            (1.0..20.0).contains(&take.case.seconds),
            "{what}: {} s",
            take.case.seconds
        );
        assert!(take.peak <= 1.0, "{what}: peak {}", take.peak);
        assert!(take.rms > 1e-3, "{what}: rms {}", take.rms);
    }
    RoundTripPlan::of(row)
        .bound
        .assert_holds(&format!("{row}, pooled"), wer, device);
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
            construct.engine_config().with_take(Some(take)),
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

/// The round trip of `row` in f32 ([`round_trip`], [`check_round_trip`]).
#[cfg(test)]
fn check_row_round_trip(row: &str) {
    use bunsen::support::testing::guarded_performance_device;

    let (device, _memory) = guarded_performance_device();
    let takes = round_trip(row, load_construct(row, &device), &device);
    check_round_trip(row, &takes, &device);
}

/// Each row's round trip in f32, transcribed by Whisper: within its plan's
/// bound, pooled ([`RoundTripPlan`]).
#[cfg(test)]
mod round_trip {
    use super::*;

    crate::voxcpm_rows!(check_row_round_trip);
}

/// The stream twin in f32, on Caramel-2 (the fine-tunes' takes stream
/// through the same engine and vocoder): each of [`stream_cases`] streamed is
/// the synthesis, within [`STREAM_SAMPLE`].
#[cfg(test)]
mod stream {
    use bunsen::support::testing::guarded_performance_device;
    use serial_test::serial;

    use super::*;

    /// The stream twin on Caramel-2.
    #[test]
    #[serial]
    fn caramel_2() {
        let (device, _memory) = guarded_performance_device();
        let gaps = stream_gaps(load_construct(MODEL, &device));
        check_stream(&gaps, &device);
    }
}
