//! Qwen3-ASR as the stream driver core's engine.
use alloc::sync::Arc;

use burn::{
    Tensor,
    module::Module,
    tensor::Device,
};

use crate::{
    errors::BunsenResult,
    kits::speech::{
        asr::{
            driver::{
                AsrEngine,
                AsrStreamContext,
                AsrStreamDriver,
                DecodeRequest,
                SpeakerCutConfig,
                WindowDecode,
                quiet_cut,
                token_ids,
                window_frames_in,
            },
            qwen3_asr::{
                Qwen3AsrConstruct,
                Qwen3AsrTranscript,
                blocks::Qwen3AsrFrontEndMeta,
            },
        },
        support::{
            MaxLevel,
            log_mel::LogMelFeatures,
        },
    },
};

/// The mel frames a full window's quiet cut must be quiet over: 90 ms.
const QUIET_SPAN_FRAMES: usize = 9;

/// The stream driver of a Qwen3-ASR model: the core's [`AsrStreamDriver`]
/// over a [`Qwen3AsrEngine`].
pub type Qwen3AsrStreamDriver = AsrStreamDriver<Qwen3AsrEngine>;

/// One Qwen3-ASR stream: the core's [`AsrStreamContext`] over a
/// [`Qwen3AsrEngine`].
pub type Qwen3AsrStreamContext = AsrStreamContext<Qwen3AsrEngine>;

/// A [`Qwen3AsrConstruct`] as an [`AsrEngine`]: what the stream driver core
/// needs of the model.
///
/// - **Features:** the construct's log-mels, streamed ([`LogMelFeatures`]), and
///   packaged per window as its front end packages an utterance: floored 8 dB
///   under the window's [`MaxLevel`], scaled, and padded with silence to the
///   front end's chunk. A window is at most the construct's
///   [`max_window`](Qwen3AsrConstruct::max_window) of frames by default, and
///   never more ([`try_with_window_seconds`](Self::try_with_window_seconds)).
/// - **Decode:**
///   [`transcribe_features`](Qwen3AsrConstruct::transcribe_features), one
///   window at a time: the greedy decoder takes one prompt. A reply's
///   transcript is one segment over the window decoded; Qwen3-ASR has no
///   timestamps, so a window is committed whole, and the grid speech regions
///   snap to is one frame. A reply with no transcript (`language None`, for
///   audio without speech) skips its window.
/// - **Cuts:** a window the core cut at its full length is cut again before it
///   is decoded, at its quietest 90 ms in its last third by mean log-mel
///   ([`quiet_cut`]), and the stream moves on from there: a window that ends
///   inside a word loses or repeats it, and the model was seen to repeat
///   phrases decoding audio past a pause.
///   [`with_quiet_cut`](Self::with_quiet_cut) turns this off. With a diarizer
///   attached, any window is first cut at a change of speaker
///   ([`SpeakerCutConfig::cut`]), so a window, committed whole, is one
///   speaker's as far as the turns go;
///   [`with_speaker_cut`](Self::with_speaker_cut) sets or turns off the
///   thresholds. A draft is never cut: it shows all the audio since the last
///   commit, over which the core times it.
/// - **Carry:** the language, the first a committed reply names.
///
/// A stream's last frame is the end padding's, and goes, as the front end's
/// extractor drops it. The frames before it are the one-shot extractor's,
/// except the last one or two of the stream: streaming reflects at the end,
/// where the one-shot extractor pads the waveform with zeros.
#[derive(Clone, Debug)]
pub struct Qwen3AsrEngine {
    construct: Arc<Qwen3AsrConstruct>,
    window_frames: usize,
    quiet_cut: bool,
    speaker_cut: Option<SpeakerCutConfig>,
    device: Device,
}

impl Qwen3AsrEngine {
    /// The engine of `construct`, on the model's device, with windows of at
    /// most its policy's [`window_seconds`](crate::kits::speech::asr::qwen3_asr::Qwen3AsrPolicy::window_seconds)
    /// ([`max_window`](Qwen3AsrConstruct::max_window) by default), each full
    /// one cut at a quiet point.
    ///
    /// # Errors
    /// As [`try_with_window_seconds`](Self::try_with_window_seconds), for the
    /// policy's window.
    pub fn try_new(construct: Arc<Qwen3AsrConstruct>) -> BunsenResult<Self> {
        let device = construct.model.devices()[0].clone();
        let seconds = construct.policy.window_seconds;
        let window_frames = Self::window_frames_for(&construct, seconds)?;
        Ok(Self {
            construct,
            window_frames,
            quiet_cut: true,
            speaker_cut: Some(SpeakerCutConfig::new()),
            device,
        })
    }

    /// The engine with a window cut at a change of speaker before it is
    /// decoded, when a diarizer is attached (the default thresholds), or
    /// `None` to decode windows as the core and the quiet cut cut them.
    pub fn with_speaker_cut(
        mut self,
        config: Option<SpeakerCutConfig>,
    ) -> Self {
        self.speaker_cut = config;
        self
    }

    /// The engine with a full window cut at its quietest point before it is
    /// decoded (`true`, the default), or decoded and committed whole.
    pub fn with_quiet_cut(
        mut self,
        on: bool,
    ) -> Self {
        self.quiet_cut = on;
        self
    }

    /// The engine with windows of at most `seconds`, rounded down to whole
    /// frames.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`](crate::errors::ConstraintError) cause, if that is
    /// under one frame, or over
    /// [`max_window`](Qwen3AsrConstruct::max_window), the most the model was
    /// trained on.
    pub fn try_with_window_seconds(
        mut self,
        seconds: f64,
    ) -> BunsenResult<Self> {
        self.window_frames = Self::window_frames_for(&self.construct, seconds)?;
        Ok(self)
    }

    /// The window of at most `seconds` over `construct`'s front end, in whole
    /// frames.
    ///
    /// # Errors
    /// As [`try_with_window_seconds`](Self::try_with_window_seconds).
    fn window_frames_for(
        construct: &Qwen3AsrConstruct,
        seconds: f64,
    ) -> BunsenResult<usize> {
        let front_end = &construct.front_end;
        window_frames_in(
            "Qwen3AsrEngine::try_with_window_seconds",
            seconds,
            front_end.sample_rate(),
            front_end.hop(),
            1,
            Some(construct.max_window() / front_end.hop()),
        )
    }

    /// The construct.
    pub fn construct(&self) -> &Arc<Qwen3AsrConstruct> {
        &self.construct
    }

    /// The frames a window is padded out to: the front end's shortest
    /// window.
    fn padded_frames(&self) -> usize {
        let front_end = &self.construct.front_end;
        front_end.min_samples() / front_end.hop()
    }

    /// Floors a window at the range below its level, scales it, and pads it
    /// with the floor, which is what silence floors to.
    ///
    /// # Arguments
    /// * `window` - `[1, frames, n_mels]` log-mels.
    ///
    /// # Returns
    /// `[n_mels, max(frames, padded_frames)]`.
    fn package(
        &self,
        window: Tensor<3>,
        level: &MaxLevel,
    ) -> Tensor<2> {
        let log_mel = &self.construct.front_end.config.log_mel;
        let [_, frames, n_mels] = window.dims();
        let width = frames.max(self.padded_frames());
        let window = if frames < width {
            let floor = level
                .max
                .clone()
                .sub_scalar(log_mel.range_clamp_db)
                .reshape([1, 1, 1])
                .expand([1, width - frames, n_mels]);
            Tensor::cat(vec![window, floor], 1)
        } else {
            window
        };
        log_mel
            .package_window(window, level.max.clone())
            .reshape([n_mels, width])
    }

    /// Lays a reply out for the core: its transcript, one segment over the
    /// window, or a skip when it has none. An
    /// [`Unheaded`](crate::kits::speech::asr::qwen3_asr::Qwen3AsrReplyForm::Unheaded) reply is committed as
    /// all transcript, as [`parse`](crate::kits::speech::asr::qwen3_asr::Qwen3AsrPromptConfig::parse) reads
    /// it; the driver has no channel to flag it on.
    fn lay_out(
        &self,
        reply: Qwen3AsrTranscript,
        frames: usize,
    ) -> WindowDecode<Qwen3AsrCarry> {
        let (_, text) = self
            .construct
            .prompt
            .split_reply(&reply.tokens, &self.construct.decoder.eos);
        let tokens: Vec<i64> = text.iter().map(|&t| t as i64).collect();
        let carry = Qwen3AsrCarry {
            language: reply.language,
        };
        if tokens.is_empty() {
            return WindowDecode::skipped(frames, carry);
        }
        WindowDecode::whole(frames, tokens, carry)
    }
}

/// What a Qwen3-ASR stream carries from one window to the next.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Qwen3AsrStreamState {
    /// The language of the stream: the first a committed reply names.
    pub language: Option<String>,
}

/// What a Qwen3-ASR decode hands back to its commit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen3AsrCarry {
    /// The language the reply names, if any.
    pub language: Option<String>,
}

impl AsrEngine for Qwen3AsrEngine {
    type Carry = Qwen3AsrCarry;
    type Features = LogMelFeatures;
    type Level = MaxLevel;
    type StreamState = Qwen3AsrStreamState;

    fn sample_rate(&self) -> usize {
        self.construct.front_end.sample_rate()
    }

    fn hop(&self) -> usize {
        self.construct.front_end.hop()
    }

    fn window_frames(&self) -> usize {
        self.window_frames
    }

    fn grid_frames(&self) -> usize {
        1
    }

    /// The extractor's `stft[..., :-1]`: the stream's last frame is the end
    /// padding's.
    fn end_frames_dropped(&self) -> usize {
        1
    }

    fn try_new_features(&self) -> BunsenResult<LogMelFeatures> {
        Ok(LogMelFeatures::new(
            self.construct.front_end.converter.clone(),
            self.device.clone(),
        ))
    }

    fn new_stream_state(&self) -> Qwen3AsrStreamState {
        Qwen3AsrStreamState::default()
    }

    fn decode(
        &self,
        requests: Vec<DecodeRequest<'_, Self>>,
    ) -> BunsenResult<Vec<WindowDecode<Qwen3AsrCarry>>> {
        requests
            .into_iter()
            .map(|request| {
                // A draft shows all the audio since the last commit, which it
                // is timed over: it is never cut.
                let cutting = !request.draft;
                let turn = cutting
                    .then(|| request.speaker_cut(self.speaker_cut.as_ref(), self))
                    .flatten();
                let mut window = request.window;
                let mut frames = window.dims()[1];
                if let Some(cut) = turn {
                    frames = cut;
                    window = window.slice_dim(1, 0..frames);
                } else if cutting && self.quiet_cut && frames >= self.window_frames {
                    let loudness: Vec<f32> = window
                        .clone()
                        .mean_dim(2)
                        .reshape([frames])
                        .into_data()
                        .convert::<f32>()
                        .try_to_vec()
                        .expect("f32 data");
                    frames = quiet_cut(&loudness, QUIET_SPAN_FRAMES).max(1);
                    window = window.slice_dim(1, 0..frames);
                }
                let features = self.package(window, &request.level);
                let reply = self.construct.transcribe_features(features, frames)?;
                Ok(self.lay_out(reply, frames))
            })
            .collect()
    }

    fn commit(
        &self,
        state: &mut Qwen3AsrStreamState,
        _transcript: &[i64],
        carry: Qwen3AsrCarry,
    ) {
        if state.language.is_none() {
            state.language = carry.language;
        }
    }

    fn text(
        &self,
        tokens: &[i64],
    ) -> BunsenResult<Option<String>> {
        let ids = token_ids(tokens.iter().copied(), "Qwen3-ASR")?;
        Ok(Some(self.construct.vocab.text(&ids)?))
    }

    /// The first language a committed reply names.
    fn language<'s>(
        &self,
        state: &'s Qwen3AsrStreamState,
    ) -> Option<&'s str> {
        state.language.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Tolerance;
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::transformers::attention::csa::QkNormPlacement,
        burner::module::ModuleInit,
        errors::testing::ErrorMatcher,
        kits::{
            language::generation::attention_lm::AttentionLmContractConfig,
            speech::{
                asr::{
                    driver::{
                        EmissionPolicy,
                        LevelPolicy,
                        StreamClock,
                        TimedTokens,
                        TranscriptEvent,
                        testing::assert_streams_through_the_core,
                    },
                    qwen3_asr::{
                        Qwen3AsrGreedyDecoderConfig,
                        Qwen3AsrPromptConfig,
                        Qwen3AsrReplyForm,
                        blocks::{
                            Qwen3Asr,
                            Qwen3AsrAudioEncoderConfig,
                            Qwen3AsrConfig,
                            Qwen3AsrFrontEndConfig,
                        },
                    },
                },
                support::{
                    LevelStatistic,
                    StreamingFeatures,
                    testing::ToneConfig,
                },
            },
            support::tokens::ByteLevelVocabulary,
        },
        support::testing::{
            assert_scalar_close,
            expect_variant,
            guarded_performance_device,
        },
    };

    /// The toy's token count.
    const VOCAB: usize = 50;

    /// An untrained toy construct: a 16-mel encoder, a 50-token text model and
    /// vocabulary, a prompt of small ids.
    fn toy_construct(
        text_token: usize,
        eos: Vec<usize>,
        device: &Device,
    ) -> Qwen3AsrConstruct {
        let config = Qwen3AsrConfig::new(
            Qwen3AsrAudioEncoderConfig::new(16, 32, 4, 64, 2, 8).with_n_window_infer(200),
            AttentionLmContractConfig::new(VOCAB, 24, 2, 4, 2, 8, 48)
                .with_rope_theta(1_000_000.0)
                .with_tied_head(true)
                .with_qk_norm(Some(QkNormPlacement::BeforeRope)),
        )
        .with_audio_token(7);
        let model: Qwen3Asr = config.init(device);
        let entries: Vec<String> = (0..VOCAB).map(|i| format!("\"t{i}\": {i}")).collect();
        let vocab =
            ByteLevelVocabulary::from_vocab_json(&format!("{{{}}}", entries.join(", ")), None)
                .unwrap();
        Qwen3AsrConstruct {
            model,
            front_end: Qwen3AsrFrontEndConfig::new().with_n_mels(16).init(device),
            vocab,
            prompt: Qwen3AsrPromptConfig::new(vec![1, 2], vec![3], text_token),
            decoder: Qwen3AsrGreedyDecoderConfig::new(eos).with_max_new_tokens(3),
            policy: Default::default(),
            presets: Default::default(),
        }
    }

    /// A window is set in seconds, rounded down to whole frames, and never
    /// past the model's range.
    #[test]
    #[serial]
    fn test_window_seconds() {
        let (device, _memory) = guarded_performance_device();
        let engine = Qwen3AsrEngine::try_new(Arc::new(toy_construct(4, vec![5], &device))).unwrap();
        assert_eq!(engine.window_frames(), 3000);
        let frames = |seconds| {
            engine
                .clone()
                .try_with_window_seconds(seconds)
                .unwrap()
                .window_frames()
        };
        assert_eq!(frames(12.345), 1234);
        assert_eq!(frames(30.0), 3000);
    }

    /// A window under one frame, past the model's range, or not finite is
    /// refused.
    #[test]
    #[serial]
    fn test_window_out_of_range_is_illegal() {
        let (device, _memory) = guarded_performance_device();
        let engine = Qwen3AsrEngine::try_new(Arc::new(toy_construct(4, vec![5], &device))).unwrap();
        for seconds in [30.5, 0.001, -1.0, f64::NAN, f64::INFINITY] {
            let error = engine.clone().try_with_window_seconds(seconds).unwrap_err();
            // {seconds}
            ErrorMatcher::constraint().assert(&error);
            assert!(
                error
                    .to_string()
                    .contains("Qwen3AsrEngine::try_with_window_seconds.seconds"),
                "{error}"
            );
        }
    }

    /// A streamed window, packaged, is the front end's one-shot features,
    /// padding included, but for the frames either side of the stream's
    /// end, where streaming reflects and the one-shot extractor pads with
    /// zeros.
    #[test]
    #[serial]
    fn test_packaging_matches_the_one_shot_front_end() {
        let (device, _memory) = guarded_performance_device();
        let engine = Qwen3AsrEngine::try_new(Arc::new(toy_construct(4, vec![5], &device))).unwrap();
        assert_eq!(engine.window_frames(), 3000);
        let samples = ToneConfig::Duration {
            seconds: 2.0,
            sample_rate: 16_000.0,
        }
        .build();

        let (one_shot, valid) = engine
            .construct()
            .front_end
            .forward(&samples, &device)
            .unwrap();
        assert_eq!(one_shot.dims(), [16, 3000]);

        let mut features = engine.try_new_features().unwrap();
        let mut frames: Vec<Tensor<3>> = features.push(&samples).unwrap().into_iter().collect();
        frames.extend(features.finish().unwrap());
        let frames = Tensor::cat(frames, 1);
        let n = frames.dims()[1] - engine.end_frames_dropped();
        let window = frames.slice_dim(1, 0..n);
        assert_eq!(n, valid);

        let level = MaxLevel::of(window.clone());
        let packaged = engine.package(window, &level);
        assert_eq!(packaged.dims(), one_shot.dims());

        for range in [0..valid - 2, valid + 2..3000] {
            packaged
                .clone()
                .slice_dim(1, range.clone())
                .to_data()
                .assert_approx_eq::<f32>(
                    &one_shot.clone().slice_dim(1, range).to_data(),
                    Tolerance::absolute(1e-4),
                );
        }
    }

    /// A headed reply of `tokens` naming `language`, without text.
    fn reply(
        tokens: Vec<usize>,
        language: Option<&str>,
    ) -> Qwen3AsrTranscript {
        Qwen3AsrTranscript {
            tokens,
            language: language.map(String::from),
            text: String::new(),
            form: Qwen3AsrReplyForm::Headed,
        }
    }

    /// The toy engine, its text token 4 and its end token 5.
    fn lay_out_engine(device: &Device) -> Qwen3AsrEngine {
        Qwen3AsrEngine::try_new(Arc::new(toy_construct(4, vec![5], device))).unwrap()
    }

    /// A reply's transcript is one segment over the window, and a reply
    /// without one skips it; either way the window is consumed.
    #[test]
    #[serial]
    fn test_lay_out() {
        let (device, _memory) = guarded_performance_device();
        let engine = lay_out_engine(&device);

        let decode = engine.lay_out(reply(vec![10, 4, 12, 13, 5, 9], Some("English")), 100);
        assert!(!decode.skip);
        assert_eq!(decode.tokens, [12, 13]);
        assert_eq!(
            decode.segments,
            [TimedTokens {
                start: 0,
                end: 100,
                tokens: vec![12, 13],
            }]
        );
        assert_eq!((decode.advance, decode.tail), (100, None));

        let silent = engine.lay_out(reply(vec![10, 4, 5], None), 100);
        assert!(silent.skip);
        assert!(silent.segments.is_empty());
        assert_eq!(silent.advance, 100);
    }

    /// The stream keeps the first language a commit names, and a later one
    /// does not replace it.
    #[test]
    #[serial]
    fn test_commit_keeps_the_first_language() {
        let (device, _memory) = guarded_performance_device();
        let engine = lay_out_engine(&device);
        let decode = engine.lay_out(reply(vec![10, 4, 12, 13, 5, 9], Some("English")), 100);
        let silent = engine.lay_out(reply(vec![10, 4, 5], None), 100);

        let mut state = engine.new_stream_state();
        engine.commit(&mut state, &[], silent.carry);
        assert_eq!(state.language, None);
        engine.commit(&mut state, &[12, 13], decode.carry);
        assert_eq!(state.language.as_deref(), Some("English"));
        engine.commit(
            &mut state,
            &[12, 13],
            Qwen3AsrCarry {
                language: Some("German".into()),
            },
        );
        assert_eq!(state.language.as_deref(), Some("English"));
    }

    /// `text` spells token ids through the vocabulary, and refuses a
    /// negative id as `Malformed`.
    #[test]
    #[serial]
    fn test_text() {
        let (device, _memory) = guarded_performance_device();
        let engine = lay_out_engine(&device);

        assert_eq!(engine.text(&[12, 13]).unwrap().as_deref(), Some("t12t13"));
        ErrorMatcher::malformed().assert_err(&engine.text(&[-1]));
    }

    /// Streamed in pieces under the offline policy, a clip shorter than a
    /// window is one committed segment over all of it.
    #[test]
    #[serial]
    fn test_streams_through_the_core() {
        let (device, _memory) = guarded_performance_device();
        // No end token, and a text token the model cannot produce: every
        // reply is three tokens of transcript.
        let engine =
            Qwen3AsrEngine::try_new(Arc::new(toy_construct(VOCAB, Vec::new(), &device))).unwrap();
        let driver = Qwen3AsrStreamDriver::try_new(engine, EmissionPolicy::offline()).unwrap();
        let samples = ToneConfig::Duration {
            seconds: 2.5,
            sample_rate: 16_000.0,
        }
        .build();
        let (events, stream) = assert_streams_through_the_core(&driver, &samples, 1_000);

        expect_variant!(let [TranscriptEvent::Committed(segment)] = events.as_slice());
        assert_eq!(segment.tokens.len(), 3);
        assert_eq!(segment.start, 0.0);
        assert_scalar_close(segment.end, 2.5, 0.011);
        assert_eq!(stream.language(), None);
    }

    /// A full window is decoded up to its quietest stretch in its last
    /// third, and the stream moves on from there; turned off, it is decoded
    /// whole.
    #[test]
    #[serial]
    fn test_full_windows_are_cut_quiet() {
        let (device, _memory) = guarded_performance_device();
        // A tone, silent from 0.8 s to 0.9 s, then sounding again to 1.6 s.
        let mut samples = ToneConfig::Duration {
            seconds: 1.6,
            sample_rate: 16_000.0,
        }
        .build();
        samples[12_800..14_400].fill(0.0);
        let commits = |engine: Qwen3AsrEngine| {
            let driver = Qwen3AsrStreamDriver::try_new(engine, EmissionPolicy::offline()).unwrap();
            let mut stream = driver
                .try_new_context(StreamClock::uniform(16_000), LevelPolicy::PerWindow)
                .unwrap();
            let mut events = Vec::new();
            for piece in samples.chunks(1_000) {
                events.extend(stream.write_read(piece).unwrap());
            }
            events.extend(stream.end_read().unwrap());
            events
                .into_iter()
                .map(|e| {
                    expect_variant!(let TranscriptEvent::Committed(segment) = e);
                    (segment.start, segment.end)
                })
                .collect::<Vec<_>>()
        };
        let engine = Qwen3AsrEngine::try_new(Arc::new(toy_construct(VOCAB, Vec::new(), &device)))
            .and_then(|e| e.try_with_window_seconds(1.0))
            .unwrap();

        let cut = commits(engine.clone());
        assert!(cut.len() >= 2, "{cut:?}");
        assert!((0.8..=0.9).contains(&cut[0].1), "{cut:?}");
        assert_eq!(cut[1].0, cut[0].1);

        let whole = commits(engine.with_quiet_cut(false));
        assert_scalar_close(whole[0].1, 1.0, 1e-9);
    }

    /// With a diarizer, a window is cut where the speaker changes, past the
    /// minimum, and each segment is the one speaker's; turned off, or with
    /// the turn before the minimum, the window is decoded whole.
    #[test]
    #[serial]
    fn test_windows_are_cut_at_speaker_turns() {
        use crate::kits::speech::{
            asr::driver::{
                MeanActivity,
                SpeakerCutConfig,
            },
            support::testing::ScriptedDiarizer,
        };

        let (device, _memory) = guarded_performance_device();
        let samples = ToneConfig::Duration {
            seconds: 4.0,
            sample_rate: 16_000.0,
        }
        .build();
        let diarizer = Arc::new(ScriptedDiarizer {
            sample_rate: 16_000,
            frame_samples: 160,
            n_speakers: 2,
            latency: 3_200,
            script: vec![(0, Some(0)), (24_000, Some(1))],
        });
        let commits = |engine: Qwen3AsrEngine| {
            let driver = Qwen3AsrStreamDriver::try_new(engine, EmissionPolicy::offline())
                .unwrap()
                .try_with_speakers(diarizer.clone(), Arc::new(MeanActivity::default()))
                .unwrap();
            let mut stream = driver
                .try_new_context(StreamClock::uniform(16_000), LevelPolicy::PerWindow)
                .unwrap();
            let mut events = Vec::new();
            for piece in samples.chunks(1_000) {
                events.extend(stream.write_read(piece).unwrap());
            }
            events.extend(stream.end_read().unwrap());
            events
                .into_iter()
                .map(|e| {
                    let s = e.segment().clone();
                    (s.start, s.end, s.speaker.map(|l| l.index))
                })
                .collect::<Vec<_>>()
        };
        let engine =
            Qwen3AsrEngine::try_new(Arc::new(toy_construct(VOCAB, Vec::new(), &device))).unwrap();

        let cut = commits(
            engine
                .clone()
                .with_speaker_cut(Some(SpeakerCutConfig::new().with_min_window_seconds(1.0))),
        );
        assert_eq!(cut.len(), 2, "{cut:?}");
        assert_eq!((cut[0].0, cut[0].2), (0.0, Some(0)));
        assert_scalar_close(cut[0].1, 1.5, 1e-9);
        assert_eq!((cut[1].0, cut[1].2), (cut[0].1, Some(1)));

        let whole = commits(engine.clone().with_speaker_cut(None));
        assert_eq!(whole.len(), 1, "{whole:?}");

        // The default minimum is 2 s: a turn at 1.5 s does not cut.
        let late = commits(engine);
        assert_eq!(
            late.len(),
            1,
            "a turn before the minimum does not cut: {late:?}"
        );
    }

    /// A draft is decoded whole, over the span the core times it to: neither
    /// the quiet cut nor the speaker cut applies. A commit of the same window
    /// is cut. Either way the decode advances by the frames it decoded,
    /// whatever the toy model makes of them.
    #[test]
    #[serial]
    fn test_drafts_are_never_cut() {
        use crate::kits::speech::diarization::SpeakerActivity;

        let (device, _memory) = guarded_performance_device();
        let engine = Qwen3AsrEngine::try_new(Arc::new(toy_construct(VOCAB, Vec::new(), &device)))
            .unwrap()
            .with_speaker_cut(Some(SpeakerCutConfig::new().with_min_window_seconds(1.0)));
        let state = Qwen3AsrStreamState::default();
        let features = |samples: &[f32], frames: usize| {
            let mut front_end = engine.try_new_features().unwrap();
            let mut out: Vec<_> = front_end.push(samples).unwrap().into_iter().collect();
            out.extend(front_end.finish().unwrap());
            Tensor::cat(out, 1).slice_dim(1, 0..frames)
        };
        let advances =
            |engine: &Qwen3AsrEngine, window: &Tensor<3>, speakers: Option<SpeakerActivity>| {
                let request = |draft| DecodeRequest {
                    state: &state,
                    transcript: &[],
                    start: 0,
                    window: window.clone(),
                    level: MaxLevel::of(window.clone()),
                    draft,
                    speakers: speakers.clone(),
                };
                let decodes = engine.decode(vec![request(false), request(true)]).unwrap();
                (decodes[0].advance, decodes[1].advance)
            };

        // A full 1 s window, silent from 0.8 s to 0.9 s: the commit is cut
        // quiet there.
        let mut samples = ToneConfig::Duration {
            seconds: 1.6,
            sample_rate: 16_000.0,
        }
        .build();
        samples[12_800..14_400].fill(0.0);
        let quiet = engine.clone().try_with_window_seconds(1.0).unwrap();
        let window = features(&samples, 100);
        let (commit, draft) = advances(&quiet, &window, None);
        assert!((80..=90).contains(&commit), "{commit}");
        assert_eq!(draft, 100);

        // 4 s, a turn at 1.5 s: the commit is cut at the turn.
        let samples = ToneConfig::Duration {
            seconds: 4.0,
            sample_rate: 16_000.0,
        }
        .build();
        let window = features(&samples, 400);
        let turn = 150;
        let probs = (0..400)
            .flat_map(|frame| if frame < turn { [1.0, 0.0] } else { [0.0, 1.0] })
            .collect();
        let activity = SpeakerActivity {
            start: 0,
            frame_samples: 160,
            n_speakers: 2,
            probs,
        };
        let (commit, draft) = advances(&engine, &window, Some(activity));
        assert_eq!(commit, turn);
        assert_eq!(draft, 400);
    }
}
