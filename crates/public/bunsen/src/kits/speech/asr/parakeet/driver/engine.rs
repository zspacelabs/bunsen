//! Parakeet as the stream driver core's engine.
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
                WindowDecode,
                WordSpan,
                token_ids,
                window_frames_in,
            },
            parakeet::{
                PARAKEET_WORD_MARK,
                ParakeetConstruct,
                ParakeetFeatures,
                ParakeetFrontEnd,
                ParakeetFrontEndMeta,
                ParakeetTdtMeta,
                TdtHypothesis,
            },
        },
        support::MomentsLevel,
    },
};

/// The stream driver of a Parakeet model: the core's [`AsrStreamDriver`]
/// over a [`ParakeetEngine`].
pub type ParakeetStreamDriver = AsrStreamDriver<ParakeetEngine>;

/// One Parakeet stream: the core's [`AsrStreamContext`] over a
/// [`ParakeetEngine`].
pub type ParakeetStreamContext = AsrStreamContext<ParakeetEngine>;

/// A [`ParakeetConstruct`] as an [`AsrEngine`]: what the stream driver core
/// needs of the model.
///
/// - **Features:** [`ParakeetFeatures`], each window normalized per mel channel
///   by its [`MomentsLevel`] as the front end normalizes an item: `(x - mean) /
///   (std + 1e-5)`, with the unbiased standard deviation. Under
///   [`PerWindow`](crate::kits::speech::asr::driver::LevelPolicy::PerWindow) a
///   window that is the whole clip is the one-shot extractor's features. A
///   window is at most [`window_frames`](AsrEngine::window_frames), 60 s by
///   default ([`try_with_window_seconds`](Self::try_with_window_seconds)).
/// - **Decode:** the encoder and the greedy transducer decode, batched across
///   requests. The tokens carry their encoder frames, and each word is a
///   segment, timed from the frame its first token is emitted on. A window the
///   core cut at its full length commits the words before a pause in its last
///   third, and the rest is decoded again with the audio after it. Any other
///   window is committed whole.
///
/// A stream's last frame is the one centred past its end, which the
/// extractor counts as padding, and goes.
#[derive(Clone, Debug)]
pub struct ParakeetEngine {
    construct: Arc<ParakeetConstruct>,
    window_frames: usize,
    device: Device,
}

impl ParakeetEngine {
    /// The engine of `construct`, on the model's device, with windows of at
    /// most its policy's [`window_seconds`](crate::kits::speech::asr::parakeet::ParakeetPolicy::window_seconds).
    ///
    /// # Errors
    /// As [`try_with_window_seconds`](Self::try_with_window_seconds), for the
    /// policy's window.
    pub fn try_new(construct: Arc<ParakeetConstruct>) -> BunsenResult<Self> {
        let device = construct.model.devices()[0].clone();
        let seconds = construct.policy.window_seconds;
        let window_frames = Self::window_frames_for(&construct, seconds)?;
        Ok(Self {
            construct,
            window_frames,
            device,
        })
    }

    /// The engine with windows of at most `seconds`, rounded down to whole
    /// encoder frames.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`](crate::errors::ConstraintError) cause, if that is
    /// under one encoder frame.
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
        construct: &ParakeetConstruct,
        seconds: f64,
    ) -> BunsenResult<usize> {
        let front_end = &construct.front_end;
        window_frames_in(
            "ParakeetEngine::try_with_window_seconds",
            seconds,
            front_end.sample_rate(),
            front_end.hop(),
            construct.model.subsampling_factor(),
            None,
        )
    }

    /// A window of [`ParakeetFeatures`] frames normalized by its level, per
    /// mel channel, as the front end normalizes an item
    /// ([`MomentsLevel::normalize`]).
    ///
    /// # Arguments
    /// * `window` - `[1, frames, n_mels]`.
    ///
    /// # Returns
    /// `[n_mels, frames]`.
    fn normalize(
        &self,
        window: Tensor<3>,
        level: &MomentsLevel,
    ) -> Tensor<2> {
        Self::normalize_with(&self.construct.front_end, window, level)
    }

    /// [`normalize`](Self::normalize) under `front_end`'s epsilon.
    fn normalize_with(
        front_end: &ParakeetFrontEnd,
        window: Tensor<3>,
        level: &MomentsLevel,
    ) -> Tensor<2> {
        let [frames, n_mels] = crate::contracts::unpack_shape_contract!(
            [1, "frames", "n_mels"],
            &window.dims(),
            &["frames", "n_mels"]
        );
        level
            .normalize(window, front_end.config.norm_epsilon)
            .reshape([frames, n_mels])
            .swap_dims(0, 1)
    }

    /// The construct.
    pub fn construct(&self) -> &Arc<ParakeetConstruct> {
        &self.construct
    }

    /// The hypothesis' words, in frames of the window: a word opens on a
    /// piece with the word mark (tokens before the first such piece are a
    /// word of their own), starts on the encoder frame its first token is
    /// emitted on, and ends where its last token ends.
    fn spans(
        &self,
        hypothesis: &TdtHypothesis,
    ) -> Vec<WordSpan> {
        let subsampling = self.construct.model.subsampling_factor();
        let vocab = &self.construct.vocab;
        let h = hypothesis;
        let opens: Vec<usize> = (0..h.tokens.len())
            .filter(|&k| {
                k == 0
                    || vocab
                        .piece(h.tokens[k])
                        .is_some_and(|p| p.starts_with(PARAKEET_WORD_MARK))
            })
            .collect();
        opens
            .iter()
            .enumerate()
            .map(|(i, &first)| {
                let last = opens.get(i + 1).map_or(h.tokens.len(), |&next| next) - 1;
                WordSpan {
                    first_token: first,
                    start: h.frames[first] * subsampling,
                    end: (h.frames[last] + h.durations[last].max(1)) * subsampling,
                }
            })
            .collect()
    }

    /// Lays a hypothesis out for the core: a segment per word, a full window
    /// cut at a pause on the encoder grid ([`WindowDecode::from_words`]).
    fn lay_out(
        &self,
        hypothesis: &TdtHypothesis,
        frames: usize,
    ) -> WindowDecode<()> {
        let tokens: Vec<i64> = hypothesis.tokens.iter().map(|&t| t as i64).collect();
        WindowDecode::from_words(
            &self.spans(hypothesis),
            tokens,
            frames,
            self.window_frames,
            self.construct.model.subsampling_factor(),
            (),
        )
    }
}

impl AsrEngine for ParakeetEngine {
    type Carry = ();
    type Features = ParakeetFeatures;
    type Level = MomentsLevel;
    type StreamState = ();

    fn sample_rate(&self) -> usize {
        self.construct.front_end.sample_rate()
    }

    fn hop(&self) -> usize {
        self.construct.front_end.hop()
    }

    fn window_frames(&self) -> usize {
        self.window_frames
    }

    /// The encoder frame: when a token can be emitted.
    fn grid_frames(&self) -> usize {
        self.construct.model.subsampling_factor()
    }

    /// The frame centred past the end, which the extractor counts as
    /// padding.
    fn end_frames_dropped(&self) -> usize {
        1
    }

    fn try_new_features(&self) -> BunsenResult<ParakeetFeatures> {
        Ok(ParakeetFeatures::new(
            self.construct.front_end.clone(),
            self.device.clone(),
        ))
    }

    fn new_stream_state(&self) {}

    /// One batch: the windows padded to the longest, each encoded and decoded
    /// over its own frames.
    fn decode(
        &self,
        requests: Vec<DecodeRequest<'_, Self>>,
    ) -> BunsenResult<Vec<WindowDecode<()>>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let lengths: Vec<usize> = requests.iter().map(|r| r.window.dims()[1]).collect();
        let longest = lengths.iter().copied().max().unwrap_or(0);
        let rows: Vec<Tensor<3>> = requests
            .into_iter()
            .map(|r| {
                let frames = r.window.dims()[1];
                let features = self.normalize(r.window, &r.level);
                let [n_mels, _] = features.dims();
                let dtype = features.dtype();
                let features = if frames < longest {
                    Tensor::cat(
                        vec![
                            features,
                            Tensor::zeros([n_mels, longest - frames], (&self.device, dtype)),
                        ],
                        1,
                    )
                } else {
                    features
                };
                features.unsqueeze_dim(0)
            })
            .collect();
        let model = &self.construct.model;
        let (encoded, encoded_lengths) = model.encode(Tensor::cat(rows, 0), Some(&lengths));
        let hypotheses = self
            .construct
            .decoder
            .decode(model, encoded, &encoded_lengths);
        Ok(hypotheses
            .into_iter()
            .zip(lengths)
            .map(|(hypothesis, frames)| self.lay_out(&hypothesis, frames))
            .collect())
    }

    fn commit(
        &self,
        _state: &mut (),
        _transcript: &[i64],
        _carry: (),
    ) {
    }

    fn text(
        &self,
        tokens: &[i64],
    ) -> BunsenResult<Option<String>> {
        let ids = token_ids(tokens.iter().copied(), "Parakeet")?;
        Ok(Some(self.construct.vocab.transcript(&ids)?))
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        prelude::TensorData,
        tensor::Tolerance,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            signals::DwStridingSubsamplingConfig,
            transformers::encoders::conformer::{
                ConformerBlockConfig,
                ConformerEncoderConfig,
            },
        },
        burner::module::ModuleInit,
        errors::testing::ErrorMatcher,
        kits::speech::{
            asr::{
                driver::{
                    EmissionPolicy,
                    TimedTokens,
                    testing::assert_streams_through_the_core,
                },
                parakeet::{
                    ParakeetFrontEndConfig,
                    ParakeetTdt,
                    ParakeetTdtConfig,
                    ParakeetVocabulary,
                },
            },
            support::{
                LevelStatistic,
                StreamingFeatures,
                testing::ToneConfig,
            },
        },
        support::testing::guarded_performance_device,
    };

    /// An untrained toy construct: a 24-mel encoder subsampling by 8, and an
    /// 11-token vocabulary, the blank last.
    fn toy_construct(device: &Device) -> ParakeetConstruct {
        let config = ParakeetTdtConfig::new(
            ConformerEncoderConfig::new(
                DwStridingSubsamplingConfig::new(24, 4, 16),
                ConformerBlockConfig::new(16, 2, 32, 5)
                    .with_bias(false)
                    .with_conv_bias(false),
                2,
            ),
            11,
            12,
        );
        let model: ParakeetTdt = config.init(device);
        let pieces = [
            "<unk>",
            "\u{2581}the",
            "\u{2581}mo",
            "on",
            ".",
            "\u{2581}why",
            "\u{2581}we",
            "\u{2581}go",
            "s",
            "t",
            "<blk>",
        ];
        ParakeetConstruct {
            model,
            front_end: ParakeetFrontEndConfig::new().with_n_mels(24).init(device),
            vocab: ParakeetVocabulary::new(pieces.map(String::from).to_vec()),
            decoder: crate::kits::speech::asr::parakeet::TdtGreedyDecoderConfig::new(),
            policy: Default::default(),
            presets: Default::default(),
        }
    }

    /// Streamed in pieces of any size and normalized by its window's level,
    /// a clip is the one-shot extractor's features, every valid frame.
    #[test]
    #[serial]
    fn test_streamed_features_are_the_front_ends() {
        let (device, _memory) = guarded_performance_device();
        let front_end: ParakeetFrontEnd = ParakeetFrontEndConfig::new().init(&device);
        let samples = ToneConfig::Samples(20_850).build();
        let wave = Tensor::<2>::from_data(
            TensorData::new(samples.clone(), [1, samples.len()]),
            &device,
        );
        let (one_shot, valid) = front_end.forward(wave, None);
        let valid = valid[0];
        assert_eq!(valid, 20_850 / 160);
        let one_shot = one_shot.slice_dim(2, 0..valid).reshape([128, valid]);

        for piece in [1, 160, 999, samples.len()] {
            let mut features = ParakeetFeatures::new(front_end.clone(), device.clone());
            let mut frames = Vec::new();
            for chunk in samples.chunks(piece) {
                frames.extend(features.push(chunk).unwrap());
            }
            frames.extend(features.finish().unwrap());
            assert!(features.finish().unwrap().is_none());
            let frames = Tensor::cat(frames, 1);
            assert_eq!(frames.dims(), [1, valid + 1, 128], "piece {piece}");

            let window = frames.slice_dim(1, 0..valid);
            let level = MomentsLevel::of(window.clone());
            ParakeetEngine::normalize_with(&front_end, window, &level)
                .to_data()
                .assert_approx_eq::<f32>(&one_shot.to_data(), Tolerance::permissive());
        }

        let mut empty = ParakeetFeatures::new(front_end, device);
        assert!(empty.push(&[]).unwrap().is_none());
        assert!(empty.finish().unwrap().is_none());
    }

    /// The toy engine on a 2 s window: 200 encoder frames, cut on a grid of
    /// 8.
    fn lay_out_engine(device: &Device) -> ParakeetEngine {
        let engine = ParakeetEngine::try_new(Arc::new(toy_construct(device)))
            .and_then(|e| e.try_with_window_seconds(2.0))
            .unwrap();
        assert_eq!(engine.window_frames(), 200);
        assert_eq!(engine.grid_frames(), 8);
        engine
    }

    /// A hypothesis of `tokens` emitted at `frames`, each lasting one frame.
    fn hypothesis(
        tokens: Vec<usize>,
        frames: Vec<usize>,
    ) -> TdtHypothesis {
        TdtHypothesis {
            durations: vec![1; tokens.len()],
            tokens,
            frames,
        }
    }

    /// "the moon. why we gos", every word early in the window.
    fn early_words() -> TdtHypothesis {
        hypothesis(vec![1, 2, 3, 4, 5, 6, 8], vec![0, 2, 3, 3, 5, 7, 8])
    }

    /// A decode's segments, as `(start, end, tokens)`.
    fn spans(d: &WindowDecode<()>) -> Vec<(usize, usize, Vec<i64>)> {
        d.segments
            .iter()
            .map(|s| (s.start, s.end, s.tokens.clone()))
            .collect::<Vec<_>>()
    }

    /// A window cut at its full length commits each word before the widest
    /// pause between words in its last third, and the rest, from the cut, is
    /// the tail.
    #[test]
    #[serial]
    fn test_lay_out_cuts_at_the_widest_late_pause() {
        let (device, _memory) = guarded_performance_device();
        let engine = lay_out_engine(&device);
        let full = engine.window_frames();

        // "the moon why we go", in encoder frames of 8: the last third opens
        // at frame 133 / 8. "why" follows the widest pause there, frames 7 to
        // 18, so the cut is at 12. Each word before it is a segment, from
        // its first token's frame to the end of its last.
        let spread = hypothesis(vec![1, 2, 3, 5, 6, 7], vec![2, 5, 6, 18, 20, 23]);
        let decode = engine.lay_out(&spread, full);
        assert_eq!(decode.tokens, [1, 2, 3, 5, 6, 7]);
        assert_eq!(
            decode.segments,
            [
                TimedTokens {
                    start: 16,
                    end: 24,
                    tokens: vec![1],
                },
                TimedTokens {
                    start: 40,
                    end: 56,
                    tokens: vec![2, 3],
                },
            ]
        );
        assert_eq!(
            decode.tail,
            Some(TimedTokens {
                start: 96,
                end: full,
                tokens: vec![5, 6, 7],
            })
        );
        assert_eq!(decode.advance, 96);
    }

    /// A window cut at its full length with no pause in its last third
    /// commits up to its last word, and that word is the tail.
    #[test]
    #[serial]
    fn test_lay_out_cuts_before_the_last_word() {
        let (device, _memory) = guarded_performance_device();
        let engine = lay_out_engine(&device);
        let full = engine.window_frames();

        // "the moon. why we gos", all early: before the last word, "we",
        // where "why" ends at frame 6.
        let decode = engine.lay_out(&early_words(), full);
        assert_eq!(
            spans(&decode),
            [(0, 8, vec![1]), (16, 32, vec![2, 3, 4]), (40, 48, vec![5]),]
        );
        assert_eq!(decode.tail.as_ref().unwrap().tokens, [6, 8]);
        assert_eq!(decode.advance, 48);
    }

    /// A window short of its full length is not cut: every word commits,
    /// the last ending a frame past its last token, and a word whose last
    /// token outlasts the next word's emission ends there.
    #[test]
    #[serial]
    fn test_lay_out_uncut_commits_every_word() {
        let (device, _memory) = guarded_performance_device();
        let engine = lay_out_engine(&device);
        let full = engine.window_frames();

        // Uncut, every word commits; the last ends a frame past its last
        // token.
        let short = engine.lay_out(&early_words(), full - 1);
        assert_eq!(short.segments.len(), 4);
        assert_eq!(short.segments[3].tokens, [6, 8]);
        assert_eq!((short.segments[3].start, short.segments[3].end), (56, 72));
        assert_eq!((short.advance, short.tail), (full - 1, None));

        // A word whose last token ends past the next word's emission ends
        // there.
        let mut overlap = hypothesis(vec![1, 5], vec![2, 3]);
        overlap.durations = vec![4, 1];
        let decode = engine.lay_out(&overlap, full - 1);
        assert_eq!(spans(&decode)[0], (16, 24, vec![1]));
    }

    /// A full window of one word is one segment, with no tail, and a window
    /// without tokens is skipped.
    #[test]
    #[serial]
    fn test_lay_out_one_word_or_none() {
        let (device, _memory) = guarded_performance_device();
        let engine = lay_out_engine(&device);
        let full = engine.window_frames();

        let one_word = engine.lay_out(&hypothesis(vec![2, 3], vec![4, 5]), full);
        assert_eq!(spans(&one_word), [(32, 48, vec![2, 3])]);
        assert_eq!((one_word.advance, one_word.tail), (full, None));

        let silent = engine.lay_out(&hypothesis(vec![], vec![]), full - 1);
        assert!(silent.skip && silent.segments.is_empty());
    }

    /// `text` spells token ids through the vocabulary, and refuses a
    /// negative id as `Malformed`.
    #[test]
    #[serial]
    fn test_text() {
        let (device, _memory) = guarded_performance_device();
        let engine = lay_out_engine(&device);

        assert_eq!(engine.text(&[5, 6]).unwrap().as_deref(), Some("why we"));
        ErrorMatcher::malformed().assert_err(&engine.text(&[-1]));
    }

    /// Streamed in pieces, a clip longer than a window commits segments in
    /// order, over the clip, each spelling its tokens.
    #[test]
    #[serial]
    fn test_streams_through_the_core() {
        let (device, _memory) = guarded_performance_device();
        let engine = ParakeetEngine::try_new(Arc::new(toy_construct(&device)))
            .and_then(|e| e.try_with_window_seconds(1.0))
            .unwrap();
        let driver = ParakeetStreamDriver::try_new(engine, EmissionPolicy::offline()).unwrap();
        assert_streams_through_the_core(&driver, &ToneConfig::Samples(40_000).build(), 1_600);
    }
}
