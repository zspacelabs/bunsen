//! Transcriptions of `jfk_moon.mp3`, in the two 30 s windows
//! `testdata/jfk_moon.json` decodes.
//!
//! Token ids are compared exactly and their differences printed, but the gates
//! are on text: a greedy argmax over 151936 logits can flip on a backend's
//! last digits and the text barely move.

use bunsen::{
    kits::speech::{
        asr::qwen3_asr::blocks::Qwen3AsrFrontEndMeta,
        support::testing::wer::{
            normalize_transcript,
            word_error_rate,
        },
    },
    support::testing::{
        DeviceMemoryGuard,
        expect_variant,
        performance_device,
    },
};

use super::*;

/// The clip every test here transcribes.
const CLIP: &str = "jfk_moon.mp3";

/// The token that ends a reply's header and begins its transcript.
const ASR_TEXT: &str = "<asr_text>";

/// The release's prompt before the audio, as ids:
/// `<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>`.
const RELEASE_PREFIX: [usize; 9] = [151_644, 8948, 198, 151_645, 198, 151_644, 872, 198, 151_669];

/// The release's prompt after the audio:
/// `<|audio_end|><|im_end|>\n<|im_start|>assistant\n`.
const RELEASE_SUFFIX: [usize; 6] = [151_670, 151_645, 198, 151_644, 77_091, 198];

/// The release's `<asr_text>`, and its end tokens, `<|endoftext|>` and
/// `<|im_end|>`.
const RELEASE_TEXT_TOKEN: usize = 151_704;
const RELEASE_EOS: [usize; 2] = [151_643, 151_645];

fn wer(
    hypothesis: &str,
    reference: &str,
) -> f64 {
    word_error_rate(
        &normalize_transcript(hypothesis),
        &normalize_transcript(reference),
    )
}

/// What each window of `fixture` says after its header.
fn reference_text(fixture: &[WindowDecode]) -> String {
    fixture
        .iter()
        .map(|w| {
            w.text
                .split_once(ASR_TEXT)
                .map_or(w.text.as_str(), |(_, t)| t)
                .trim()
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Transcribes the fixture's windows with the pretrained `name`, reports
/// where its ids part from `fixture`'s, and returns the WERs against the
/// fixture's text and against the clip's transcript.
fn transcribe_windows(
    name: &str,
    fixture: &[WindowDecode],
) -> (f64, f64) {
    let device = performance_device();
    let _memory = DeviceMemoryGuard::new(&device);
    let construct = load_construct(name, &device);
    let rate = construct.front_end.sample_rate();
    let samples = speech_clip(CLIP);
    // Every row's template and end tokens, read from its vocabulary, are the
    // release's ids.
    assert_eq!(
        (
            construct.prompt.prefix.as_slice(),
            construct.prompt.suffix.as_slice(),
            construct.prompt.text_token
        ),
        (&RELEASE_PREFIX[..], &RELEASE_SUFFIX[..], RELEASE_TEXT_TOKEN),
        "{name}: the prompt"
    );
    assert_eq!(construct.decoder.eos, RELEASE_EOS, "{name}: the end tokens");

    let mut texts = Vec::new();
    for window in fixture {
        let end = (window.end * rate).min(samples.len());
        let transcript = construct
            .transcribe(&samples[window.start * rate..end], &device)
            .expect("transcribe");
        let theirs: Vec<usize> = window.ids.iter().map(|&t| t as usize).collect();
        match transcript
            .tokens
            .iter()
            .zip(&theirs)
            .position(|(a, b)| a != b)
        {
            None if transcript.tokens.len() == theirs.len() => {
                eprintln!("{name} {}s: ids identical ({})", window.start, theirs.len())
            }
            first => eprintln!(
                "{name} {}s: ids differ at {first:?} (ours {}, theirs {})",
                window.start,
                transcript.tokens.len(),
                theirs.len()
            ),
        }
        assert_eq!(transcript.language.as_deref(), Some("English"), "{name}");
        assert_eq!(
            transcript.form,
            bunsen::kits::speech::asr::qwen3_asr::Qwen3AsrReplyForm::Headed,
            "{name}"
        );
        texts.push(transcript.text);
    }
    let text = texts.join(" ");
    let against_reference = wer(&text, &reference_text(fixture));
    let against_truth = wer(&text, &speech_transcript(CLIP));
    eprintln!("{name}: {text}");
    eprintln!("WER vs transformers {against_reference:.4}, vs transcript {against_truth:.4}");
    (against_reference, against_truth)
}

/// Each row decodes what `transformers` decodes.
mod transcribes_like_transformers {
    use serial_test::serial;

    use super::*;

    /// bunsen on Qwen's base weights decodes what `transformers` decodes.
    #[test]
    #[serial]
    fn qwen3_asr_0_6b() {
        let (reference, truth) =
            transcribe_windows("qwen/qwen3-asr-0.6b", &speech_reference().base);
        // Measured on wgpu: 0.0 (ids identical) and 0.0085.
        assert!(reference <= 0.0, "WER vs transformers {reference}");
        assert!(truth <= 0.02, "WER vs the transcript {truth}");
    }

    /// bunsen's Phonon-1 decodes what `transformers` decodes on the same dense
    /// weights. Its transcript is further from the truth than the base model's:
    /// it repeats a sentence, as `transformers` does on these weights.
    #[test]
    #[serial]
    fn phonon_1() {
        let (reference, truth) = transcribe_windows("fermion/phonon-1", &speech_reference().audio6);
        // Measured on wgpu: 0.0 (ids identical) and 0.1026.
        assert!(reference <= 0.0, "WER vs transformers {reference}");
        assert!(truth <= 0.12, "WER vs the transcript {truth}");
    }

    /// bunsen's Phonon-1-Micro decodes what `transformers` decodes.
    #[test]
    #[serial]
    fn phonon_1_micro() {
        let (reference, truth) =
            transcribe_windows("fermion/phonon-1-micro", &speech_reference().micro);
        // Measured on wgpu: 0.0 (ids identical) and 0.1111.
        assert!(reference <= 0.0, "WER vs transformers {reference}");
        assert!(truth <= 0.13, "WER vs the transcript {truth}");
    }

    /// bunsen's Phonon-1-Big decodes what `transformers` decodes.
    #[test]
    #[serial]
    fn phonon_1_big() {
        let (reference, truth) =
            transcribe_windows("fermion/phonon-1-big", &speech_reference().parity);
        // Measured on wgpu: 0.0 (ids identical) and 0.0513.
        assert!(reference <= 0.0, "WER vs transformers {reference}");
        assert!(truth <= 0.07, "WER vs the transcript {truth}");
    }
}

/// The stream driver held to the model's own one-shot decode: what CI runs,
/// on the smallest Qwen3-ASR.
mod driver {
    use bunsen::support::testing::guarded_performance_device;
    use serial_test::serial;

    use super::*;

    /// Phonon-1-Micro's stream driver, fed the clip in 0.1 s pieces under the
    /// offline policy without the quiet cut, decodes each 30 s window as the
    /// construct decodes those samples in one shot, window for window, within
    /// [`EDGE_WER`]: the stream's features differ from the one-shot
    /// extractor's at a window's edges, which can move a word there, and no
    /// more (a dropped, repeated or misplaced chunk moves far more).
    #[test]
    #[serial]
    fn phonon_1_micro() {
        use bunsen::kits::speech::asr::{
            driver::{
                EmissionPolicy,
                LevelPolicy,
                StreamClock,
                TranscriptEvent,
            },
            qwen3_asr::driver::{
                Qwen3AsrEngine,
                Qwen3AsrStreamDriver,
            },
        };

        const WINDOW_SECONDS: usize = 30;
        /// Measured on wgpu: 0.0 and 0.0175 (one edge word of 57).
        const EDGE_WER: f64 = 0.02;
        let (device, _memory) = guarded_performance_device();
        let construct = load_construct("fermion/phonon-1-micro", &device);
        let rate = construct.front_end.sample_rate();
        let engine = Qwen3AsrEngine::try_new(construct.clone())
            .unwrap()
            .with_quiet_cut(false);
        let driver = Qwen3AsrStreamDriver::try_new(engine, EmissionPolicy::offline()).unwrap();
        let mut stream = driver
            .try_new_context(StreamClock::uniform(rate), LevelPolicy::PerWindow)
            .unwrap();
        let samples = speech_clip(CLIP);
        let mut events = Vec::new();
        for piece in samples.chunks(rate / 10) {
            events.extend(stream.write_read(piece).unwrap());
        }
        events.extend(stream.end_read().unwrap());

        let streamed: Vec<String> = events
            .iter()
            .map(|event| {
                expect_variant!(let TranscriptEvent::Committed(segment) = event);
                segment.text.clone().expect("the engine has a vocabulary")
            })
            .collect();
        let windows = samples.len().div_ceil(WINDOW_SECONDS * rate);
        assert_eq!(streamed.len(), windows, "one segment per window");
        for (w, text) in streamed.iter().enumerate() {
            let start = w * WINDOW_SECONDS * rate;
            let end = (start + WINDOW_SECONDS * rate).min(samples.len());
            let one_shot = construct
                .transcribe(&samples[start..end], &device)
                .expect("transcribe");
            let against_one_shot = wer(text, &one_shot.text);
            eprintln!("window {w}: WER vs one-shot {against_one_shot:.4}: {text:?}");
            assert!(
                against_one_shot <= EDGE_WER,
                "window {w}: WER vs one-shot {against_one_shot}\n  driver:   {text}\n  one-shot: {}",
                one_shot.text
            );
        }
    }
}

mod stream_driver_transcribes_like_transformers {
    use bunsen::support::testing::guarded_performance_device;
    use serial_test::serial;

    use super::*;

    /// The stream driver, fed the clip in 0.1 s pieces under the offline
    /// policy, decodes the fixture's two windows as the construct does: its
    /// windows are the same 30 s, and its features differ from the one-shot
    /// extractor's only at the windows' edges.
    #[test]
    #[serial]
    fn qwen3_asr_0_6b() {
        use bunsen::kits::speech::asr::{
            driver::{
                EmissionPolicy,
                LevelPolicy,
                StreamClock,
                TranscriptEvent,
            },
            qwen3_asr::driver::{
                Qwen3AsrEngine,
                Qwen3AsrStreamDriver,
            },
        };

        let (device, _memory) = guarded_performance_device();
        let construct = load_construct("qwen/qwen3-asr-0.6b", &device);
        let rate = construct.front_end.sample_rate();
        // Without the quiet cut, a full window is decoded whole: the fixture's
        // windows.
        let engine = Qwen3AsrEngine::try_new(construct)
            .unwrap()
            .with_quiet_cut(false);
        let driver = Qwen3AsrStreamDriver::try_new(engine, EmissionPolicy::offline()).unwrap();
        let mut stream = driver
            .try_new_context(StreamClock::uniform(rate), LevelPolicy::PerWindow)
            .unwrap();

        let samples = speech_clip(CLIP);
        let mut events = Vec::new();
        for piece in samples.chunks(rate / 10) {
            events.extend(stream.write_read(piece).unwrap());
        }
        events.extend(stream.end_read().unwrap());

        let fixture = &speech_reference().base;
        let mut texts = Vec::new();
        for event in &events {
            expect_variant!(let TranscriptEvent::Committed(segment) = event);
            eprintln!(
                "{:.2}-{:.2}s: {:?}",
                segment.start, segment.end, segment.text
            );
            texts.push(segment.text.clone().expect("the engine has a vocabulary"));
        }
        assert_eq!(texts.len(), fixture.len(), "one segment per window");
        assert_eq!(stream.language(), Some("English"));

        let text = texts.join(" ");
        let against_reference = wer(&text, &reference_text(fixture));
        let against_truth = wer(&text, &speech_transcript(CLIP));
        eprintln!("driver: {text}");
        eprintln!("WER vs transformers {against_reference:.4}, vs transcript {against_truth:.4}");
        // Measured on wgpu: 0.0 and 0.0085, the construct's own.
        assert!(
            against_reference <= 0.0,
            "WER vs transformers {against_reference}"
        );
        assert!(
            against_truth <= 0.02,
            "WER vs the transcript {against_truth}"
        );
    }
}

/// The clip through bunsen's Qwen3-ASR stream driver, fed in 0.1 s pieces
/// under the offline policy: each full 30 s window is cut at its quietest
/// stretch in its last third, decoded up to there, and the stream moves on
/// from the cut.
///
/// # Returns
/// The committed texts, joined.
fn stream_quiet_cut(name: &str) -> String {
    use bunsen::kits::speech::asr::{
        driver::{
            EmissionPolicy,
            LevelPolicy,
            StreamClock,
            TranscriptEvent,
        },
        qwen3_asr::driver::{
            Qwen3AsrEngine,
            Qwen3AsrStreamDriver,
        },
    };

    let device = performance_device();
    let _memory = DeviceMemoryGuard::new(&device);
    let construct = load_construct(name, &device);
    let rate = construct.front_end.sample_rate();
    let engine = Qwen3AsrEngine::try_new(construct).unwrap();
    let driver = Qwen3AsrStreamDriver::try_new(engine, EmissionPolicy::offline()).unwrap();
    let mut stream = driver
        .try_new_context(StreamClock::uniform(rate), LevelPolicy::PerWindow)
        .unwrap();
    let samples = speech_clip(CLIP);
    let mut events = Vec::new();
    for piece in samples.chunks(rate / 10) {
        events.extend(stream.write_read(piece).unwrap());
    }
    events.extend(stream.end_read().unwrap());

    let mut texts = Vec::new();
    for event in &events {
        expect_variant!(let TranscriptEvent::Committed(segment) = event);
        eprintln!(
            "{name} {:.2}-{:.2}s: {:?}",
            segment.start, segment.end, segment.text
        );
        texts.push(segment.text.clone().expect("the engine has a vocabulary"));
    }
    texts.join(" ")
}

/// Cut quiet, the windows neither lose nor repeat words at the cuts: the
/// clip says "we choose to go to the moon" three times (Phonon-1 says it a
/// fourth time decoding the first 30 s whole), and the transcript is at
/// least as close to the truth as the fixed windows'.
///
/// Measured on wgpu: WER 0.0 (base) and 0.0171 (Phonon-1), the phrase
/// three times each.
fn check_cuts_full_windows_quiet(name: &str) {
    {
        let text = stream_quiet_cut(name);
        let against_truth = wer(&text, &speech_transcript(CLIP));
        let phrase = normalize_transcript(&text)
            .join(" ")
            .matches("we choose to go to the moon")
            .count();
        eprintln!("{name}: {text}");
        eprintln!("{name}: WER vs transcript {against_truth:.4}, the phrase {phrase} times");
        assert_eq!(phrase, 3, "{name}: {text}");
        assert!(
            against_truth <= 0.03,
            "{name}: WER vs the transcript {against_truth}"
        );
    }
}

mod stream_driver_cuts_full_windows_quiet {
    use serial_test::serial;

    use super::*;

    #[test]
    #[serial]
    fn qwen3_asr_0_6b() {
        check_cuts_full_windows_quiet("qwen/qwen3-asr-0.6b");
    }

    #[test]
    #[serial]
    fn phonon_1() {
        check_cuts_full_windows_quiet("fermion/phonon-1");
    }
}
