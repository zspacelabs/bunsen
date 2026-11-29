use alloc::sync::Arc;
use core::fmt::Debug;

use burn::{
    Tensor,
    config::Config,
    prelude::{
        Int,
        TensorData,
    },
    tensor::{
        Device,
        activation::softmax,
    },
};

use crate::{
    kits::{
        speech::asr::whisper::{
            Whisper,
            WhisperMeta,
            driver::WhisperSpecialIds,
            logit_filters::RestrictToLanguages,
        },
        support::decoding::{
            LogitFilter,
            MaximumLikelihoodRanker,
            PoolRelease,
            SearchConfig,
            SequenceRanker,
            TokenSearch,
        },
    },
    ops::{
        repeat::repeat_interleave,
        split::split_padded,
    },
};

/// Splits a mel spectrogram into fixed-width windows along the frame axis,
/// zero-padding the last window to full width.
///
/// # Arguments
/// * `mels` - `[batch, n_mels, frames]`.
/// * `window` - frames per window; the model's audio context width.
///
/// # Returns
/// A vec of `[batch, n_mels, window]` sized tensors.
pub fn split_mel_windows(
    mels: Tensor<3>,
    window: usize,
) -> Vec<Tensor<3>> {
    split_padded(mels, window, 2)
}

/// Greedy decoding of one mel window.
///
/// The prompt is what upstream calls the initial tokens: the SOT sequence
/// (`<|startoftranscript|>`, and for a multilingual model the language and
/// task tokens), with `<|notimestamps|>` when timestamps are not wanted,
/// optionally preceded by `<|startofprev|>` and the previous window's text.
#[derive(Config, Debug)]
pub struct GreedyDecodeConfig {
    /// The tokens fed before the first sampled one; at least one.
    pub prompt: Vec<i64>,

    /// The token that ends a sequence: `<|endoftext|>`.
    pub eot_token: i64,

    /// The most tokens to sample per window.
    #[config(default = 224)]
    pub max_tokens: usize,
}

/// Decoding of mel windows: the prompt, the stop token, the cap, and the
/// search.
#[derive(Config, Debug)]
pub struct DecodeConfig {
    /// The tokens fed before the first sampled one; at least one.
    pub prompt: Vec<i64>,

    /// The token that ends a sequence: `<|endoftext|>`.
    pub eot_token: i64,

    /// The most tokens to sample per window.
    #[config(default = 224)]
    pub max_tokens: usize,

    /// The search: beam width, temperature and trajectories, ranking.
    #[config(default = "SearchConfig::new()")]
    pub search: SearchConfig,

    /// `<|startoftranscript|>`, to find the position the no-speech
    /// probability is read at; with `no_speech_token`, enables the probe.
    #[config(default = "None")]
    pub sot_token: Option<i64>,

    /// `<|nospeech|>`, whose probability at the sot position is read from
    /// the first forward.
    #[config(default = "None")]
    pub no_speech_token: Option<i64>,

    /// Whether a beam search's beams share their audio's cross-attention
    /// cache (the tower's first level) or each carries a copy (the ground,
    /// kept as the oracle). The decode is the same either way; the copies
    /// are not.
    #[config(default = true)]
    pub shared_cross_kv: bool,
}

/// What a decode says about one audio, beyond its ids.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedTokens {
    /// The generated ids, after the prompt and without the stop token.
    pub tokens: Vec<i64>,

    /// The cumulative log probability of `tokens`.
    pub sum_logprob: f32,

    /// The probability of `<|nospeech|>` at the sot position of the first
    /// forward, when the config asked for it.
    pub no_speech_prob: Option<f32>,

    /// The temperature the decode ran at.
    pub temperature: f64,
}

impl DecodedTokens {
    /// Upstream's `avg_logprob`: the cumulative log probability per token,
    /// counting the stop token.
    pub fn avg_logprob(&self) -> f64 {
        f64::from(self.sum_logprob) / (self.tokens.len() as f64 + 1.0)
    }
}

impl DecodeConfig {
    /// The search this config asks for ([`SearchConfig::init_search`]),
    /// stopping at `<|endoftext|>` and feeding a finished row the first
    /// prompt token.
    pub fn init_decoder(&self) -> Box<dyn TokenSearch> {
        self.search.init_search(&[self.eot_token], self.prompt[0])
    }

    /// The ranker this config asks for.
    pub fn init_ranker(&self) -> MaximumLikelihoodRanker {
        self.search.init_ranker()
    }
}

impl From<&GreedyDecodeConfig> for DecodeConfig {
    fn from(config: &GreedyDecodeConfig) -> Self {
        Self::new(config.prompt.clone(), config.eot_token).with_max_tokens(config.max_tokens)
    }
}

/// The `[rows, step_len]` tensor that feeds a step.
fn feed_tensor(
    feed: &[i64],
    step_len: usize,
    device: &Device,
) -> Tensor<2, Int> {
    let rows = feed.len() / step_len;
    Tensor::from_data(TensorData::new(feed.to_vec(), [rows, step_len]), device)
}

impl Whisper {
    /// Decodes a batch of mel windows.
    ///
    /// # Arguments
    /// * `mels` - `[batch, n_mels, frames]`, `frames` the audio context width;
    ///   every row is decoded against its own audio.
    /// * `config` - the prompt, stop token, cap, and search width.
    /// * `filters` - applied to the logits every step, in order, before the
    ///   search sees them.
    ///
    /// # Returns
    /// The generated ids per row, after the prompt and without the stop
    /// token.
    ///
    /// # Panics
    /// If the batch is empty, the window is not the audio context width, or
    /// the prompt is empty.
    pub fn decode_windows(
        &self,
        mels: Tensor<3>,
        config: &DecodeConfig,
        filters: &[Arc<dyn LogitFilter>],
    ) -> Vec<Vec<i64>> {
        self.decode_windows_full(mels, config, filters)
            .into_iter()
            .map(|d| d.tokens)
            .collect()
    }

    /// [`Self::decode_windows`] with everything the search knows about
    /// each audio: the ids, their log probability, and the no-speech
    /// probability when probed.
    pub fn decode_windows_full(
        &self,
        mels: Tensor<3>,
        config: &DecodeConfig,
        filters: &[Arc<dyn LogitFilter>],
    ) -> Vec<DecodedTokens> {
        // A window is the model's audio context wide.
        let [n_audio] = crate::contracts::unpack_shape_contract!(
            ["n_audio", "n_mels", "frames"],
            &mels.dims(),
            &["n_audio"],
            &[("frames", self.max_audio_ctx())]
        );
        assert!(n_audio > 0, "decode needs at least one row");
        let xa = self.forward_encoder(mels);
        self.decode_features_full(xa, config, filters)
    }

    /// [`Self::decode_windows`] with an explicit search, whose group size
    /// decides the width; the config's `search` is then the given search's
    /// own business.
    pub fn decode_windows_with(
        &self,
        mels: Tensor<3>,
        config: &DecodeConfig,
        decoder: &mut dyn TokenSearch,
        filters: &[Arc<dyn LogitFilter>],
    ) -> Vec<Vec<i64>> {
        // A window is the model's audio context wide.
        let [n_audio] = crate::contracts::unpack_shape_contract!(
            ["n_audio", "n_mels", "frames"],
            &mels.dims(),
            &["n_audio"],
            &[("frames", self.max_audio_ctx())]
        );
        assert!(n_audio > 0, "decode needs at least one row");
        let xa = self.forward_encoder(mels);
        self.decode_features_with(xa, config, decoder, filters)
    }

    /// [`Self::decode_windows`] from the encoder's output, for a caller
    /// that has already run [`Whisper::forward_encoder`] and wants to use
    /// its features twice, as language detection does.
    ///
    /// # Arguments
    /// * `xa` - `[batch, positions, d_model]`, one row per audio.
    pub fn decode_features(
        &self,
        xa: Tensor<3>,
        config: &DecodeConfig,
        filters: &[Arc<dyn LogitFilter>],
    ) -> Vec<Vec<i64>> {
        self.decode_features_full(xa, config, filters)
            .into_iter()
            .map(|d| d.tokens)
            .collect()
    }

    /// [`Self::decode_features`] with everything the search knows about
    /// each audio: the ids, their log probability, and the no-speech
    /// probability when probed.
    pub fn decode_features_full(
        &self,
        xa: Tensor<3>,
        config: &DecodeConfig,
        filters: &[Arc<dyn LogitFilter>],
    ) -> Vec<DecodedTokens> {
        self.search(xa, config, config.init_decoder().as_mut(), filters)
    }

    /// [`Self::decode_features`] with an explicit search.
    pub fn decode_features_with(
        &self,
        xa: Tensor<3>,
        config: &DecodeConfig,
        decoder: &mut dyn TokenSearch,
        filters: &[Arc<dyn LogitFilter>],
    ) -> Vec<Vec<i64>> {
        self.search(xa, config, decoder, filters)
            .into_iter()
            .map(|d| d.tokens)
            .collect()
    }

    /// The one loop: feeds the prompt, steps the search against the cache
    /// until it completes or the cap is hit, and ranks what finished.
    ///
    /// # Arguments
    /// * `xa` - `[batch, positions, d_model]`, one row per audio.
    /// * `decoder` - the search, whose group size widens the batch.
    pub fn search(
        &self,
        xa: Tensor<3>,
        config: &DecodeConfig,
        decoder: &mut dyn TokenSearch,
        filters: &[Arc<dyn LogitFilter>],
    ) -> Vec<DecodedTokens> {
        let n_audio = xa.dims()[0];
        assert!(n_audio > 0, "decode needs at least one row");
        assert!(!config.prompt.is_empty(), "prompt must not be empty");

        decoder.reset();
        let k = decoder.group_size();
        let rows = n_audio * k;
        let prompt_len = config.prompt.len();

        let device = xa.device();
        let mut cache = if k > 1 && !config.shared_cross_kv {
            // Ground level: cross-KV materialized per beam.
            self.decoder
                .new_cache(repeat_interleave::<3, 4, _>(xa, k, 0))
        } else {
            self.decoder.new_cache_grouped(xa, k)
        };

        let mut tokens: Vec<Vec<i64>> = vec![config.prompt.clone(); rows];
        let mut sum_logprobs = vec![0f32; rows];
        let mut no_speech: Option<Vec<f32>> = None;

        // Where the no-speech probability is read: the sot position of the
        // first forward, on the raw logits.
        let probe = match (config.sot_token, config.no_speech_token) {
            (Some(sot), Some(no_speech)) => config
                .prompt
                .iter()
                .rposition(|&t| t == sot)
                .map(|at| (at, no_speech)),
            _ => None,
        };

        let mut feed: Vec<i64> = config.prompt.repeat(rows);
        let mut step_len = prompt_len;
        let pool = PoolRelease::default();

        for step in 0..config.max_tokens {
            let logits = self
                .decoder
                .forward_cached(feed_tensor(&feed, step_len, &device), &mut cache);
            let [_, positions, vocab] = logits.dims();

            if step == 0
                && let Some((at, no_speech_id)) = probe
                && let Ok(id) = usize::try_from(no_speech_id)
                && id < vocab
            {
                let at_sot: Tensor<2> = logits
                    .clone()
                    .slice_dim(1, at as isize..(at + 1) as isize)
                    .reshape([rows, vocab]);
                let probs = softmax(at_sot, 1).slice_dim(1, id as isize..(id + 1) as isize);
                no_speech = Some(probs.into_data().try_into_vec_as::<f32>().unwrap());
            }

            let last = positions - 1;
            let mut logits: Tensor<2> = logits
                .slice_dim(1, last as isize..(last + 1) as isize)
                .reshape([rows, vocab]);

            for filter in filters {
                logits = filter.apply(logits, &tokens, prompt_len);
            }

            let (next, completed) =
                decoder.update(&mut tokens, logits, &mut sum_logprobs, &mut |sources| {
                    cache.reorder(sources)
                });
            if completed {
                break;
            }

            feed = next;
            step_len = 1;
            pool.after_step(step, &device);

            if cache.pos() >= self.max_text_ctx() {
                break;
            }
        }

        let ranker = config.init_ranker();
        decoder
            .finalize(tokens, sum_logprobs, prompt_len)
            .into_iter()
            .enumerate()
            .map(|(audio, candidates)| {
                let best = ranker.rank(&candidates);
                let candidate = candidates
                    .into_iter()
                    .nth(best)
                    .expect("the ranker picked a candidate");
                DecodedTokens {
                    tokens: candidate.tokens,
                    sum_logprob: candidate.sum_logprob,
                    no_speech_prob: no_speech.as_ref().map(|p| p[audio * k]),
                    temperature: config.search.temperature,
                }
            })
            .collect()
    }

    /// Detects the language of each audio: upstream's `detect_language`,
    /// one decoder step over `<|startoftranscript|>` restricted to the
    /// language block.
    ///
    /// # Arguments
    /// * `xa` - the encoder's output, one row per audio.
    /// * `ids` - a multilingual layout.
    ///
    /// # Returns
    /// The language token per audio.
    pub fn detect_language(
        &self,
        xa: Tensor<3>,
        ids: &WhisperSpecialIds,
    ) -> Vec<i64> {
        let config = DecodeConfig::new(vec![ids.sot], ids.eot).with_max_tokens(1);
        let filters: [Arc<dyn LogitFilter>; 1] = [Arc::new(RestrictToLanguages::new(ids))];
        self.decode_features(xa, &config, &filters)
            .into_iter()
            .map(|row| row[0])
            .collect()
    }

    /// Greedily decodes a batch of mel windows, each against its own audio.
    ///
    /// Rows finish independently: a row that emits the stop token stops
    /// growing while the rest continue, and the batch stops when every row
    /// has finished or `max_tokens` is reached.
    ///
    /// # Arguments
    /// * `mels` - `[batch, n_mels, frames]`, `frames` the audio context width.
    ///
    /// # Returns
    /// The generated ids per row, without the stop token.
    ///
    /// # Panics
    /// If the batch is empty, the window is not the audio context width, or
    /// the prompt is empty.
    pub fn decode_window_batched(
        &self,
        mels: Tensor<3>,
        config: &GreedyDecodeConfig,
    ) -> Vec<Vec<i64>> {
        self.decode_windows(mels, &DecodeConfig::from(config), &[])
    }

    /// Greedily decodes one mel window.
    ///
    /// # Arguments
    /// * `mels` - `[1, n_mels, frames]`, `frames` the audio context width.
    ///
    /// # Panics
    /// If the batch is not one.
    pub fn decode_window(
        &self,
        mels: Tensor<3>,
        config: &GreedyDecodeConfig,
    ) -> Vec<i64> {
        crate::contracts::assert_shape_contract!(
            ["batch", "n_mels", "frames"],
            &mels.dims(),
            &[("batch", 1)]
        );

        self.decode_window_batched(mels, config)
            .pop()
            .expect("one row in, one row out")
    }

    /// Greedily decodes a whole spectrogram window by window, with the same
    /// prompt for every window.
    ///
    /// # Arguments
    /// * `mels` - `[1, n_mels, frames]`, any length; split with
    ///   [`split_mel_windows`].
    ///
    /// # Returns
    /// One id sequence per window.
    pub fn decode_chunked(
        &self,
        mels: Tensor<3>,
        config: &GreedyDecodeConfig,
    ) -> Vec<Vec<i64>> {
        split_mel_windows(mels, self.max_audio_ctx())
            .into_iter()
            .map(|window| self.decode_window(window, config))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::{
        kits::speech::asr::whisper::testing::tiny_whisper,
        support::testing::{
            guarded_performance_device,
            seeded_tensor,
            tensor_to_vec_as,
        },
    };

    /// A tiny model, sized so the attention has whole heads.
    fn tiny_model(device: &burn::prelude::Device) -> Whisper {
        tiny_whisper(32, 12, None, device)
    }

    /// `split_mel_windows` cuts the mels into whole windows, padding a ragged
    /// tail, or a clip shorter than one window, up to a window rather than
    /// dropping it.
    #[test]
    #[serial]
    fn test_mel_windows_splits_and_pads() {
        let (device, _memory) = guarded_performance_device();
        let (batch, n_mels, window) = (1, 4, 10);

        // Exactly two windows.
        let exact: Tensor<3> =
            seeded_tensor(101, [batch, n_mels, 20], Distribution::Default, &device);
        let windows = split_mel_windows(exact, window);
        assert_eq!(windows.len(), 2);
        assert!(windows.iter().all(|w| w.dims() == [batch, n_mels, window]));

        // A ragged tail is padded up, not dropped.
        let ragged: Tensor<3> =
            seeded_tensor(102, [batch, n_mels, 25], Distribution::Default, &device);
        let windows = split_mel_windows(ragged, window);
        assert_eq!(windows.len(), 3);
        assert!(windows.iter().all(|w| w.dims() == [batch, n_mels, window]));

        // Shorter than one window still gives one padded window.
        let short: Tensor<3> =
            seeded_tensor(103, [batch, n_mels, 3], Distribution::Default, &device);
        assert_eq!(split_mel_windows(short, window).len(), 1);
    }

    /// The padded tail must be zeros, and the kept part must be untouched.
    #[test]
    #[serial]
    fn test_mel_windows_preserves_content() {
        let (device, _memory) = guarded_performance_device();
        let frames = 7;

        let mels: Tensor<3> = Tensor::from_data(
            TensorData::new(
                (0..frames).map(|f| (f + 1) as f64).collect::<Vec<_>>(),
                [1, 1, frames],
            ),
            &device,
        );

        let windows = split_mel_windows(mels, 10);
        assert_eq!(windows.len(), 1);

        // Converted on the host: not every backend can cast to f64 on device.
        let got: Vec<f64> = tensor_to_vec_as::<f64, _>(&windows[0]);

        assert_eq!(got, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0, 0.0, 0.0]);
    }

    /// `decode_window` stops at `max_tokens` when the stop token never comes,
    /// and every id it emits is inside the vocabulary.
    #[test]
    #[serial]
    fn test_decode_window_respects_the_token_cap() {
        let (device, _memory) = guarded_performance_device();
        let model = tiny_model(&device);

        let mels: Tensor<3> = seeded_tensor(
            104,
            [1, model.n_mels(), model.max_audio_ctx()],
            Distribution::Default,
            &device,
        );

        // An unreachable stop token, so only the cap can end this.
        let config = GreedyDecodeConfig::new(vec![1, 2], -1).with_max_tokens(5);
        let out = model.decode_window(mels, &config);

        assert!(
            out.len() <= 5,
            "generated {} tokens against a cap of 5",
            out.len(),
        );
        assert!(
            out.iter()
                .all(|&t| t >= 0 && (t as usize) < model.vocab_size()),
            "generated an id outside the vocabulary",
        );
    }

    /// A stop token the model must emit immediately: every id is a stop.
    #[test]
    #[serial]
    fn test_decode_window_stops_on_eot() {
        let (device, _memory) = guarded_performance_device();
        let model = tiny_model(&device);

        let mels: Tensor<3> = seeded_tensor(
            105,
            [1, model.n_mels(), model.max_audio_ctx()],
            Distribution::Default,
            &device,
        );

        // Whatever the argmax picks, run it once to learn it, then make that
        // id the stop token: the decode must then produce nothing.
        let probe = GreedyDecodeConfig::new(vec![1, 2], -1).with_max_tokens(1);
        let first = model.decode_window(mels.clone(), &probe);
        assert_eq!(first.len(), 1);

        let config = GreedyDecodeConfig::new(vec![1, 2], first[0]).with_max_tokens(5);
        assert!(
            model.decode_window(mels, &config).is_empty(),
            "decoding did not stop on the first emitted token",
        );
    }

    /// `decode_chunked` decodes every window of the clip, the ragged tail
    /// included.
    #[test]
    #[serial]
    fn test_decode_chunked_covers_every_window() {
        let (device, _memory) = guarded_performance_device();
        let model = tiny_model(&device);
        let window = model.max_audio_ctx();

        // Two and a half windows.
        let mels: Tensor<3> = seeded_tensor(
            106,
            [1, model.n_mels(), window * 2 + window / 2],
            Distribution::Default,
            &device,
        );

        let config = GreedyDecodeConfig::new(vec![1], -1).with_max_tokens(3);
        let per_window = model.decode_chunked(mels, &config);

        assert_eq!(
            per_window.len(),
            3,
            "the ragged tail must get its own window"
        );
    }
    /// **The batching contract.** A batched decode must give each row exactly
    /// what decoding that row alone gives.
    ///
    /// This is what a mis-laid-out prompt, a transposed argmax, or leaking one
    /// row's tokens into another would break — and none of those would change
    /// a shape.
    #[test]
    #[serial]
    fn test_batched_decode_matches_individual() {
        let (device, _memory) = guarded_performance_device();
        let model = tiny_model(&device);
        let (batch, window) = (3, model.max_audio_ctx());

        // Distinct rows, so agreement is not trivially satisfied.
        let mels: Tensor<3> = seeded_tensor(
            107,
            [batch, model.n_mels(), window],
            Distribution::Default,
            &device,
        );

        // Unreachable stop token: every row runs to the cap, which exercises
        // the stepping rather than the early exit.
        let config = GreedyDecodeConfig::new(vec![1, 2], -1).with_max_tokens(6);

        let batched = model.decode_window_batched(mels.clone(), &config);
        assert_eq!(batched.len(), batch);

        for row in 0..batch {
            let alone = model.decode_window(
                mels.clone().slice_dim(0, row as isize..(row + 1) as isize),
                &config,
            );
            assert_eq!(
                batched[row], alone,
                "row {row} differs from its solo decode"
            );
        }
    }

    /// Rows stop independently: one row's `eot_token` must not truncate the
    /// others.
    #[test]
    #[serial]
    fn test_batched_rows_finish_independently() {
        let (device, _memory) = guarded_performance_device();
        let model = tiny_model(&device);
        let (batch, window) = (3, model.max_audio_ctx());

        let mels: Tensor<3> = seeded_tensor(
            108,
            [batch, model.n_mels(), window],
            Distribution::Default,
            &device,
        );

        // Learn what row 0 emits first, then make that its stop token. Row 0
        // finishes immediately; the others should be unaffected.
        let probe = GreedyDecodeConfig::new(vec![1, 2], -1).with_max_tokens(1);
        let first_of_row0 = model.decode_window(mels.clone().slice_dim(0, 0..1), &probe)[0];

        let config = GreedyDecodeConfig::new(vec![1, 2], first_of_row0).with_max_tokens(6);
        let batched = model.decode_window_batched(mels.clone(), &config);

        assert!(
            batched[0].is_empty(),
            "row 0 should stop on its first token"
        );

        // Every row must still match its solo decode under the same config.
        for row in 0..batch {
            let alone = model.decode_window(
                mels.clone().slice_dim(0, row as isize..(row + 1) as isize),
                &config,
            );
            assert_eq!(
                batched[row], alone,
                "row {row} was affected by another row finishing",
            );
        }
    }

    /// The search seam: the beam decoder at width one is the greedy decoder
    /// (I7), the cache permutes as the search asks, and the filters reach it.
    #[cfg(test)]
    mod search {
        use burn::tensor::{
            Distribution,
            Tolerance,
        };
        use serial_test::serial;

        use super::*;
        use crate::{
            kits::{
                speech::asr::whisper::testing::tiny_whisper,
                support::decoding::{
                    BeamSearch,
                    SuppressTokens,
                },
            },
            support::testing::{
                assert_scalar_close,
                guarded_performance_device,
                seeded_tensor,
            },
        };

        type F = f32;

        const VOCAB: usize = 32;
        const EOT: i64 = 31;

        /// A tiny model, seeded so a near-tie ranks the same way every run.
        fn tiny_model(device: &burn::prelude::Device) -> Whisper {
            tiny_whisper(VOCAB, 12, Some(11), device)
        }

        fn windows(
            n: usize,
            device: &burn::prelude::Device,
        ) -> Tensor<3> {
            seeded_tensor(109, [n, 8, 16], Distribution::Default, device)
        }

        /// I7: a beam search of width one returns exactly what greedy returns,
        /// row for row, with and without a cap in the way.
        #[test]
        #[serial]
        fn test_beam_of_one_is_greedy() {
            let (device, _memory) = guarded_performance_device();
            let model = tiny_model(&device);
            let mels = windows(3, &device);

            for max_tokens in [2, 224] {
                let config = DecodeConfig::new(vec![1, 2], EOT).with_max_tokens(max_tokens);
                let greedy = model.decode_windows(mels.clone(), &config, &[]);

                let mut beam = BeamSearch::new(1, [EOT], None);
                let wide = model.decode_windows_with(mels.clone(), &config, &mut beam, &[]);
                assert_eq!(wide, greedy, "beam of one at a cap of {max_tokens}");
                assert!(greedy.iter().all(|row| row.len() <= max_tokens));
            }
        }

        /// A wider beam decodes every audio to something within the cap, and
        /// the same thing every time.
        #[test]
        #[serial]
        fn test_beam_search_runs_wider() {
            let (device, _memory) = guarded_performance_device();
            let model = tiny_model(&device);
            let mels = windows(2, &device);

            let config = DecodeConfig::new(vec![1, 2], EOT)
                .with_max_tokens(6)
                .with_search(
                    SearchConfig::new()
                        .with_beam_size(3)
                        .with_patience(Some(2.0)),
                );
            let first = model.decode_windows(mels.clone(), &config, &[]);
            assert_eq!(first.len(), 2, "one answer per audio, not per beam");
            assert!(first.iter().all(|row| row.len() <= 6));
            assert!(first.iter().all(|row| !row.contains(&EOT)));

            let again = model.decode_windows(mels, &config, &[]);
            assert_eq!(again, first);
        }

        /// Reordering the cache is the same as having built it in that order:
        /// two rows with the same audio, swapped, continue as the swapped
        /// build would.
        #[test]
        #[serial]
        fn test_reorder_permutes_the_self_attention_cache() {
            let (device, _memory) = guarded_performance_device();
            let model = tiny_model(&device);
            let mels = windows(1, &device).repeat_dim(0, 2);

            let prompts = |rows: Vec<i64>| feed_tensor(&rows, 2, &device);
            let next = feed_tensor(&[5, 5], 1, &device);

            let mut swapped = model.decoder.new_cache(model.forward_encoder(mels.clone()));
            model
                .decoder
                .forward_cached(prompts(vec![1, 2, 3, 4]), &mut swapped);
            swapped.reorder(&[1, 0]);
            let after_swap = model.decoder.forward_cached(next.clone(), &mut swapped);

            let mut built = model.decoder.new_cache(model.forward_encoder(mels.clone()));
            model
                .decoder
                .forward_cached(prompts(vec![3, 4, 1, 2]), &mut built);
            let as_built = model.decoder.forward_cached(next.clone(), &mut built);

            after_swap
                .to_data_as::<F>()
                .assert_approx_eq::<F>(&as_built.to_data_as::<F>(), Tolerance::permissive());

            // Duplicating a row is a branch: both rows continue identically.
            let mut branched = model.decoder.new_cache(model.forward_encoder(mels));
            model
                .decoder
                .forward_cached(prompts(vec![1, 2, 3, 4]), &mut branched);
            branched.reorder(&[0, 0]);
            let both = model.decoder.forward_cached(next, &mut branched);
            let [_, positions, vocab] = both.dims();
            let row0 = both.clone().slice_dim(0, 0..1).reshape([positions, vocab]);
            let row1 = both.slice_dim(0, 1..2).reshape([positions, vocab]);
            row0.to_data_as::<F>()
                .assert_approx_eq::<F>(&row1.to_data_as::<F>(), Tolerance::permissive());
        }

        /// Filters are consulted every step: with everything but one id
        /// suppressed, greedy emits that id to the cap, and a beam of two
        /// emits only its two allowed ids.
        #[test]
        #[serial]
        fn test_filters_reach_the_search() {
            let (device, _memory) = guarded_performance_device();
            let model = tiny_model(&device);
            let mels = windows(1, &device);

            let only = |allowed: &[i64]| -> Vec<Arc<dyn LogitFilter>> {
                let ids = (0..VOCAB as i64).filter(|id| !allowed.contains(id));
                vec![Arc::new(SuppressTokens::new(ids))]
            };

            let config = DecodeConfig::new(vec![1, 2], EOT).with_max_tokens(4);
            let out = model.decode_windows(mels.clone(), &config, &only(&[7]));
            assert_eq!(out, vec![vec![7, 7, 7, 7]]);

            let config = config.with_search(SearchConfig::new().with_beam_size(2));
            let out = model.decode_windows(mels, &config, &only(&[7, 9]));
            assert_eq!(out[0].len(), 4);
            assert!(out[0].iter().all(|t| *t == 7 || *t == 9), "{out:?}");
        }

        /// Sampling with best-of: one answer per audio from three
        /// trajectories, repeatable under the backend's seed, each with the
        /// no-speech probability the probe was asked for.
        #[test]
        #[serial]
        fn test_sampling_best_of() {
            let (device, _memory) = guarded_performance_device();
            let model = tiny_model(&device);
            let mels = windows(2, &device);

            // The prompt opens with 1, so that is the "sot" the probe reads at;
            // 7 stands in for <|nospeech|>.
            let config = DecodeConfig::new(vec![1, 2], EOT)
                .with_max_tokens(4)
                .with_search(
                    SearchConfig::new()
                        .with_temperature(0.7)
                        .with_best_of(Some(3)),
                )
                .with_sot_token(Some(1))
                .with_no_speech_token(Some(7));

            device.seed(3);
            let first = model.decode_windows_full(mels.clone(), &config, &[]);
            assert_eq!(first.len(), 2, "one answer per audio, not per trajectory");
            for d in &first {
                assert_eq!(d.temperature, 0.7);
                assert!(d.tokens.len() <= 4);
                let p = d.no_speech_prob.expect("probed");
                assert!((0.0..=1.0).contains(&p), "{p}");
                assert!(d.sum_logprob <= 0.0);
                assert!(d.avg_logprob() <= 0.0);
            }

            device.seed(3);
            let again = model.decode_windows_full(mels, &config, &[]);
            assert_eq!(again, first, "repeatable under the seed");
        }

        /// A decode not asked to probe reads no no-speech probability, and
        /// by default it is greedy, at temperature zero.
        #[test]
        #[serial]
        fn test_unprobed_decode_reads_nothing() {
            let (device, _memory) = guarded_performance_device();
            let model = tiny_model(&device);
            let mels = windows(2, &device);

            let plain = model.decode_windows_full(
                mels,
                &DecodeConfig::new(vec![1, 2], EOT).with_max_tokens(4),
                &[],
            );
            assert!(
                plain
                    .iter()
                    .all(|d| d.no_speech_prob.is_none() && d.temperature == 0.0)
            );
        }

        /// **I10, at the cache.** A cross-attention cache shared by a group of
        /// rows says what a cache with a copy per row says: the same logits
        /// over a prompt, a permutation of the self-attention cache, and a step
        /// after it.
        #[test]
        #[serial]
        fn test_shared_cross_kv_matches_materialized() {
            let (device, _memory) = guarded_performance_device();
            let model = tiny_model(&device);
            let xa = model.forward_encoder(windows(2, &device));
            let group = 3;

            let mut shared = model.decoder.new_cache_grouped(xa.clone(), group);
            assert_eq!(shared.group(), group);
            let mut materialized = model
                .decoder
                .new_cache(repeat_interleave::<3, 4, _>(xa, group, 0));
            assert_eq!(materialized.group(), 1);

            // Six rows: audio 0's three beams, audio 1's three, with different
            // prompts so the rows are told apart.
            let prompts = feed_tensor(&[1, 2, 1, 3, 1, 4, 2, 1, 3, 1, 4, 1], 2, &device);
            let a = model.decoder.forward_cached(prompts.clone(), &mut shared);
            let b = model.decoder.forward_cached(prompts, &mut materialized);
            a.to_data_as::<F>()
                .assert_approx_eq::<F>(&b.to_data_as::<F>(), Tolerance::permissive());

            // Beams branch: the same permutation on both, then a step.
            let sources = [1, 0, 1, 5, 5, 3];
            shared.reorder(&sources);
            materialized.reorder(&sources);
            let next = feed_tensor(&[7, 8, 9, 7, 8, 9], 1, &device);
            let a = model.decoder.forward_cached(next.clone(), &mut shared);
            let b = model.decoder.forward_cached(next, &mut materialized);
            a.to_data_as::<F>()
                .assert_approx_eq::<F>(&b.to_data_as::<F>(), Tolerance::permissive());
        }

        /// **I10, at the search.** A beam search on the shared cache returns
        /// what the materialized ground returns: the same ids and the same
        /// score, within tolerance. Under a ramp that keeps the untrained
        /// model's candidates apart, so a last-bit difference between the two
        /// kernel shapes cannot flip a near-tie.
        #[test]
        #[serial]
        fn test_beam_search_on_shared_cross_kv_is_the_ground() {
            #[derive(Debug)]
            struct Ramp;
            impl LogitFilter for Ramp {
                fn apply(
                    &self,
                    logits: Tensor<2>,
                    _tokens: &[Vec<i64>],
                    _prompt_len: usize,
                ) -> Tensor<2> {
                    let [rows, vocab] = logits.dims();
                    let ramp: Tensor<1> =
                        Tensor::arange(0..vocab as i64, &logits.device()).float() * 0.05;
                    logits + ramp.unsqueeze::<2>().expand([rows, vocab])
                }
            }
            let filters: Vec<Arc<dyn LogitFilter>> = vec![Arc::new(Ramp)];

            let (device, _memory) = guarded_performance_device();
            let model = tiny_model(&device);
            let mels = windows(2, &device);
            let base = DecodeConfig::new(vec![1, 2], EOT)
                .with_max_tokens(6)
                .with_search(SearchConfig::new().with_beam_size(3));

            let shared = model.decode_windows_full(mels.clone(), &base, &filters);
            let ground = model.decode_windows_full(
                mels,
                &base.clone().with_shared_cross_kv(false),
                &filters,
            );
            assert_eq!(shared.len(), 2);
            for (s, g) in shared.iter().zip(&ground) {
                assert_eq!(s.tokens, g.tokens);
                assert_scalar_close(s.sum_logprob, g.sum_logprob, 1e-3);
            }
        }
    }
}
