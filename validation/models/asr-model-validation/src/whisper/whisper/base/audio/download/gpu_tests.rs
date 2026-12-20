use std::sync::Arc;

#[cfg(feature = "whisper-reference")]
use bunsen::support::testing::{
    DeviceTolerance,
    NamedTolerance,
    TestBackend,
    int_tensor_to_vec,
};
use bunsen::{
    kits::{
        speech::{
            asr::{
                driver::{
                    LevelPolicy,
                    StreamClock,
                },
                whisper::{
                    DecodeConfig,
                    GreedyDecodeConfig,
                    Whisper,
                    driver::{
                        WhisperEngineConfig,
                        WhisperTask,
                    },
                    logit_filters::ApplyTimestampRules,
                    split_mel_windows,
                },
            },
            support::testing::wer::text_error_rate,
        },
        support::decoding::{
            LogitFilter,
            SearchConfig,
        },
    },
    support::testing::guarded_performance_device,
};
use burn::Tensor;
#[cfg(feature = "whisper-reference")]
use burn::prelude::{
    Device,
    Int,
    TensorData,
};
use serial_test::serial;

use crate::whisper::whisper::{
    N_FRAMES,
    base::audio::{
        FIXTURES,
        Reference,
        SAMPLE_RATE,
        Vocab,
        bunsen_model,
        clip_mels,
        report,
        report_id_diff,
        samples,
        to_text,
        transcript,
        vocab,
    },
};
#[cfg(feature = "whisper-reference")]
use crate::whisper::whisper::{
    N_MELS,
    reference,
};

#[cfg(feature = "whisper-reference")]
type F = f32;

/// The prompt and stop token, derived from the layout rather than written
/// down: `<|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|>`, then
/// `<|endoftext|>`.
fn decode_config(table: &Vocab) -> GreedyDecodeConfig {
    let prompt = table
        .policy
        .sot_sequence(Some("en"), Some(WhisperTask::Transcribe), false)
        .expect("a multilingual layout");
    GreedyDecodeConfig::new(prompt, table.policy.ids().eot)
}

#[cfg(feature = "whisper-reference")]
/// Splits log-mels into the encoder's fixed windows, zero-padding
/// the last.
fn windows_of(
    mels: Tensor<3>,
    device: &Device,
) -> Vec<Tensor<3>> {
    let frames = mels.dims()[2];
    (0..frames.div_ceil(N_FRAMES))
        .map(|w| {
            let start = (w * N_FRAMES) as isize;
            let end = ((w + 1) * N_FRAMES).min(frames) as isize;
            let win = mels.clone().slice_dim(2, start..end);

            let have = win.dims()[2];
            if have < N_FRAMES {
                Tensor::cat(
                    vec![win, Tensor::zeros([1, N_MELS, N_FRAMES - have], device)],
                    2,
                )
            } else {
                win
            }
        })
        .collect()
}

#[cfg(feature = "whisper-reference")]
/// Greedily decodes one window against the reference decoder.
///
/// The export is KV-cache-free, so the whole prefix is re-fed every
/// step — which is slow, and exactly why bunsen has a cache.
fn greedy_reference(
    decoder: &reference::DecoderModel,
    xa: Tensor<3>,
    device: &Device,
    config: &GreedyDecodeConfig,
) -> Vec<i64> {
    let mut prefix = config.prompt.clone();
    let mut out = Vec::new();

    for _ in 0..224 {
        let len = prefix.len();
        let tokens: Tensor<2, Int> =
            Tensor::from_data(TensorData::new(prefix.clone(), [1, len]), device);

        let picked: Vec<i64> = int_tensor_to_vec(
            &decoder
                .forward(tokens, xa.clone())
                .0
                .slice_dim(1, (len - 1) as isize..len as isize)
                .argmax(2),
        );

        if picked[0] == config.eot_token {
            break;
        }
        out.push(picked[0]);
        prefix.push(picked[0]);
    }

    out
}

/// **The agreement gate.** bunsen must decode what `openai-whisper`
/// decodes, on the same audio and the same windowing.
#[test]
#[serial]
fn test_bunsen_agrees_with_openai_reference() {
    let (device, _memory) = guarded_performance_device();

    let table = vocab();
    let model = bunsen_model(&device);
    let config = decode_config(&table);

    for fixture in FIXTURES {
        let mels = clip_mels(fixture.name, &device);
        let reference = Reference::load(fixture.name);
        let mine = model.decode_chunked(mels, &config);
        report_id_diff(
            "openai-reference",
            fixture.name,
            &mine,
            &reference.window_tokens(),
        );

        let got = to_text(&table, &mine);
        let want = reference.text();
        let wer = text_error_rate(&got, &want);

        eprintln!("{}: bunsen WER vs openai-whisper {wer:.4}", fixture.name);
        assert!(
            wer <= fixture.max_reference_wer,
            "{}",
            report(
                "openai-reference",
                fixture.name,
                &got,
                &want,
                wer,
                fixture.max_reference_wer,
            ),
        );
    }
}

/// The tolerance of [`test_onnx_encoder_matches_bunsen_on_real_audio`]:
/// burn's `rel_abs(1e-1, 2e-2)`.
///
/// On CUDA, whose TF32 matmuls round differently: relative `1e-1` and
/// absolute `2e-1`, about twice its largest error in validation's cuda f32
/// pass (0.10).
#[cfg(feature = "whisper-reference")]
const REAL_AUDIO_ENCODER: NamedTolerance =
    NamedTolerance::new("real audio encoder", 1e-1, 2e-2).on_backend(TestBackend::Cuda, 1e-1, 2e-1);

#[cfg(feature = "whisper-reference")]
/// The encoder comparison, on **real** log-mels rather than
/// synthetic ones.
///
/// Real speech is not the same test: `synthetic_mels` is a bounded
/// sawtooth, while a log-mel spectrogram has the dynamic range and the
/// near-silent bins a mis-scaled layer norm would show up in.
#[test]
#[serial]
fn test_onnx_encoder_matches_bunsen_on_real_audio() {
    let (device, _memory) = guarded_performance_device();

    let reference = reference::EncoderModel::load_pretrained(&device);
    let ours = bunsen_model(&device);

    for fixture in FIXTURES {
        let mels = clip_mels(fixture.name, &device);
        for (w, window) in windows_of(mels, &device).into_iter().enumerate() {
            let theirs = reference.forward(window.clone());
            let mine = ours.forward_encoder(window);

            assert_eq!(mine.dims(), theirs.dims(), "{} window {w}", fixture.name);
            mine.to_data_as::<F>()
                .assert_approx_eq::<F>(&theirs.to_data_as::<F>(), REAL_AUDIO_ENCODER.on(&device));
        }
    }
}

#[cfg(feature = "whisper-reference")]
/// **The ONNX reference transcribes the clip**, independent of bunsen:
/// the ONNX encoder feeds the ONNX decoder.
#[test]
#[serial]
fn test_onnx_reference_transcribes_real_audio() {
    let (device, _memory) = guarded_performance_device();

    let table = vocab();
    let reference_enc = reference::EncoderModel::load_pretrained(&device);
    let reference_dec = reference::DecoderModel::load_pretrained(&device);
    let config = decode_config(&table);

    for fixture in FIXTURES {
        let mels = clip_mels(fixture.name, &device);
        let ids: Vec<Vec<i64>> = windows_of(mels, &device)
            .into_iter()
            .map(|window| {
                let xa = reference_enc.forward(window);
                greedy_reference(&reference_dec, xa, &device, &config)
            })
            .collect();

        let got = to_text(&table, &ids);
        let want = transcript(fixture.name);
        let wer = text_error_rate(&got, &want);

        eprintln!("{}: onnx WER vs transcript {wer:.4}", fixture.name);
        assert!(
            wer <= fixture.max_wer,
            "{}",
            report(
                "onnx-transcript",
                fixture.name,
                &got,
                &want,
                wer,
                fixture.max_wer
            ),
        );
    }
}

#[cfg(feature = "whisper-reference")]
/// **The agreement gate, end to end.** bunsen and the ONNX reference
/// must transcribe the same clip to the same words.
///
/// This is the one that catches what the staged comparisons let
/// through: each stage can agree inside tolerance while the
/// composition diverges, because a greedy argmax turns a small
/// numerical difference into a different word.
#[test]
#[serial]
fn test_onnx_reference_and_bunsen_transcribe_alike() {
    let (device, _memory) = guarded_performance_device();

    let table = vocab();
    let reference_enc = reference::EncoderModel::load_pretrained(&device);
    let reference_dec = reference::DecoderModel::load_pretrained(&device);
    let ours = bunsen_model(&device);
    let config = decode_config(&table);

    for fixture in FIXTURES {
        let mels = clip_mels(fixture.name, &device);

        let mut theirs = Vec::new();
        let mut mine = Vec::new();
        for window in windows_of(mels, &device) {
            let xa = reference_enc.forward(window.clone());
            theirs.push(greedy_reference(&reference_dec, xa, &device, &config));
            mine.push(ours.decode_window(window, &config));
        }
        report_id_diff("onnx-reference", fixture.name, &mine, &theirs);

        let (want, got) = (to_text(&table, &theirs), to_text(&table, &mine));
        let wer = text_error_rate(&got, &want);

        eprintln!("{}: bunsen WER vs onnx reference {wer:.4}", fixture.name);
        assert!(
            wer <= fixture.max_reference_wer,
            "{}",
            report(
                "onnx-reference",
                fixture.name,
                &got,
                &want,
                wer,
                fixture.max_reference_wer,
            ),
        );
    }
}

/// **The accuracy gate.** Real audio, real weights, judged against the
/// ground-truth transcript.
#[test]
#[serial]
fn test_bunsen_accuracy_against_transcript() {
    let (device, _memory) = guarded_performance_device();

    let table = vocab();
    let model = bunsen_model(&device);
    let config = decode_config(&table);

    for fixture in FIXTURES {
        let mels = clip_mels(fixture.name, &device);
        let per_window = model.decode_chunked(mels, &config);
        assert_eq!(per_window.len(), fixture.windows, "{}", fixture.name);

        let got = to_text(&table, &per_window);
        let want = transcript(fixture.name);
        let wer = text_error_rate(&got, &want);

        eprintln!("{}: bunsen WER vs transcript {wer:.4}", fixture.name);
        assert!(
            wer <= fixture.max_wer,
            "{}",
            report(
                "transcript",
                fixture.name,
                &got,
                &want,
                wer,
                fixture.max_wer
            ),
        );
    }
}

/// One window's decode under `config` and `filters`, per window of the clip.
fn decode_filtered(
    model: &Whisper,
    mels: Tensor<3>,
    config: &DecodeConfig,
    filters: &[Arc<dyn LogitFilter>],
) -> Vec<Vec<i64>> {
    split_mel_windows(mels, N_FRAMES)
        .into_iter()
        .map(|window| {
            model
                .decode_windows(window, config, filters)
                .pop()
                .expect("one row in, one row out")
        })
        .collect()
}

/// **The filtered gate.** `openai-whisper` decodes under two filters by
/// default, `suppress_blank` and `suppress_tokens=-1`; bunsen under the
/// same filters, derived from the rank file alone, must still decode what
/// the reference decodes.
#[test]
#[serial]
fn test_bunsen_agrees_with_openai_reference_under_default_filters() {
    let (device, _memory) = guarded_performance_device();

    let table = vocab();
    let model = bunsen_model(&device);
    let config = DecodeConfig::from(&decode_config(&table));
    let filters = table.policy.ids().default_filters(&table.ranks);

    for fixture in FIXTURES {
        let reference = Reference::load(fixture.name);
        let mine = decode_filtered(&model, clip_mels(fixture.name, &device), &config, &filters);
        report_id_diff(
            "openai-reference-filtered",
            fixture.name,
            &mine,
            &reference.window_tokens(),
        );

        let got = to_text(&table, &mine);
        let want = reference.text();
        let wer = text_error_rate(&got, &want);

        eprintln!(
            "{}: bunsen (filtered) WER vs openai-whisper {wer:.4}",
            fixture.name
        );
        assert!(
            wer <= fixture.max_reference_wer,
            "{}",
            report(
                "openai-reference-filtered",
                fixture.name,
                &got,
                &want,
                wer,
                fixture.max_reference_wer,
            ),
        );
    }
}

/// **The beam gate** (I7 at width five). With upstream's default filters
/// and five beams, bunsen must decode what `openai-whisper` decodes with
/// `beam_size=5`: the same candidates, deduplicated, ranked and finished
/// the same way.
#[test]
#[serial]
fn test_bunsen_beam_agrees_with_openai_reference() {
    let (device, _memory) = guarded_performance_device();

    let table = vocab();
    let model = bunsen_model(&device);
    let config = DecodeConfig::from(&decode_config(&table))
        .with_search(SearchConfig::new().with_beam_size(5));
    let filters = table.policy.ids().default_filters(&table.ranks);

    for fixture in FIXTURES {
        let reference = Reference::load(fixture.name);
        let mine = decode_filtered(&model, clip_mels(fixture.name, &device), &config, &filters);
        report_id_diff(
            "openai-beam5",
            fixture.name,
            &mine,
            &reference.beam5_tokens(),
        );

        let got = to_text(&table, &mine);
        let want = reference.beam5_text();
        let wer = text_error_rate(&got, &want);

        eprintln!(
            "{}: bunsen beam-5 WER vs openai-whisper beam-5 {wer:.4}",
            fixture.name
        );
        assert!(
            wer <= fixture.max_reference_wer,
            "{}",
            report(
                "openai-beam5",
                fixture.name,
                &got,
                &want,
                wer,
                fixture.max_reference_wer,
            ),
        );
    }
}

/// **The timestamp gate.** Fixed windows prompted for timestamps, under
/// upstream's default filters and its timestamp rules, decode to the
/// timestamped reference: the rules' every clause, on real logits.
#[test]
#[serial]
fn test_bunsen_timestamps_agree_with_openai_reference() {
    let (device, _memory) = guarded_performance_device();

    let table = vocab();
    let model = bunsen_model(&device);
    let ids = table.policy.ids();
    let prompt = table
        .policy
        .sot_sequence(Some("en"), Some(WhisperTask::Transcribe), true)
        .expect("a multilingual layout");
    let config = DecodeConfig::new(prompt, ids.eot);
    let mut filters = ids.default_filters(&table.ranks);
    filters.push(std::sync::Arc::new(ApplyTimestampRules::new(ids, Some(50))));

    for fixture in FIXTURES {
        let reference = Reference::load(fixture.name);
        let mine = decode_filtered(&model, clip_mels(fixture.name, &device), &config, &filters);
        report_id_diff(
            "openai-timestamps",
            fixture.name,
            &mine,
            &reference.timestamped_tokens(),
        );

        let got = to_text(&table, &mine);
        let want = reference.timestamped_text();
        let wer = text_error_rate(&got, &want);

        eprintln!(
            "{}: bunsen (timestamps) WER vs openai-whisper {wer:.4}",
            fixture.name
        );
        assert!(
            wer <= fixture.max_reference_wer,
            "{}",
            report(
                "openai-timestamps",
                fixture.name,
                &got,
                &want,
                wer,
                fixture.max_reference_wer,
            ),
        );
    }
}

/// **The seek-loop gate.** The driver, offline with timestamps and the
/// prompt carry, over the whole clip in one push: the segments
/// `transcribe()` produced, with their times, through a stream clock from
/// zero.
#[test]
#[serial]
fn test_bunsen_driver_transcribes_like_openai() {
    let (device, _memory) = guarded_performance_device();

    let table = vocab();
    let driver = WhisperEngineConfig::new()
        .with_language(Some("en".to_string()))
        .with_timestamps(true)
        .try_init(
            std::sync::Arc::new(bunsen::kits::speech::asr::whisper::WhisperConstruct::new(
                bunsen_model(&device),
                table.policy.clone(),
            )),
            &device,
        )
        .and_then(|engine| {
            bunsen::kits::speech::asr::driver::AsrStreamDriver::try_new(
                engine,
                bunsen::kits::speech::asr::driver::EmissionPolicy::offline(),
            )
        })
        .expect("a multilingual layout with a language")
        .with_logit_filters(table.policy.ids().default_filters(&table.ranks));

    for fixture in FIXTURES {
        let reference = Reference::load(fixture.name);
        let mut ctx = driver
            .try_new_context(StreamClock::uniform(SAMPLE_RATE), LevelPolicy::Running)
            .expect("a stream at the model's rate");
        let mut emissions = ctx
            .write_read(&samples(fixture.name))
            .expect("the push decodes");
        emissions.extend(ctx.end_read().expect("the flush decodes"));

        let mine: Vec<Vec<i64>> = emissions
            .iter()
            .map(|e| e.segment().tokens.clone())
            .collect();
        let theirs: Vec<Vec<i64>> = reference
            .transcribe
            .segments
            .iter()
            .map(|s| s.tokens.clone())
            .collect();
        report_id_diff("openai-transcribe", fixture.name, &mine, &theirs);
        for (i, (e, s)) in emissions
            .iter()
            .zip(&reference.transcribe.segments)
            .enumerate()
        {
            let (a, b) = (e.segment().start, e.segment().end);
            eprintln!(
                "{}: segment {i}: bunsen {a:.2}-{b:.2} vs openai {:.2}-{:.2}",
                fixture.name, s.start, s.end
            );
        }

        let got = to_text(&table, &mine);
        let want = reference.transcribe.text.clone();
        let wer = text_error_rate(&got, &want);
        eprintln!(
            "{}: bunsen (driver) WER vs openai transcribe() {wer:.4}",
            fixture.name
        );
        assert!(
            wer <= fixture.max_reference_wer,
            "{}",
            report(
                "openai-transcribe",
                fixture.name,
                &got,
                &want,
                wer,
                fixture.max_reference_wer,
            ),
        );

        assert_eq!(
            emissions.len(),
            reference.transcribe.segments.len(),
            "{}: segment count",
            fixture.name
        );
        for (i, (e, s)) in emissions
            .iter()
            .zip(&reference.transcribe.segments)
            .enumerate()
        {
            assert!(e.is_committed(), "offline commits everything");
            assert!(
                (e.segment().start - s.start).abs() < 1e-6
                    && (e.segment().end - s.end).abs() < 1e-6,
                "{}: segment {i} times: {:.4}-{:.4} vs {:.4}-{:.4}",
                fixture.name,
                e.segment().start,
                e.segment().end,
                s.start,
                s.end,
            );
        }
    }
}

/// **Language detection.** One step over `<|startoftranscript|>` with only
/// the language block to choose from says the clip is English.
#[test]
#[serial]
fn test_bunsen_detects_the_language() {
    let (device, _memory) = guarded_performance_device();

    let table = vocab();
    let model = bunsen_model(&device);

    for fixture in FIXTURES {
        let windows = split_mel_windows(clip_mels(fixture.name, &device), N_FRAMES);
        let xa = model.forward_encoder(windows[0].clone());
        let token = model.detect_language(xa, table.policy.ids())[0];
        assert_eq!(
            table.policy.language_code(token),
            Some("en"),
            "{}",
            fixture.name
        );
    }
}
