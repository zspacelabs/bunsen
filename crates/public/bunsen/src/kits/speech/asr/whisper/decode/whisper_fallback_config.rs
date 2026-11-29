//! # Fallback: the temperature ladder and its thresholds.

use std::io::Write;

use burn::config::Config;
use flate2::{
    Compression,
    write::ZlibEncoder,
};

use crate::kits::{
    speech::asr::whisper::decode::{
        DecodeConfig,
        DecodedTokens,
    },
    support::decoding::TemperatureLadder,
};

/// The ladder and the thresholds that climb it.
///
/// Upstream's `transcribe()` decodes each window at temperature zero and,
/// when the result looks bad (too repetitive by its zlib compression
/// ratio, or too improbable by its average log probability), decodes it
/// again at the next temperature of a ladder, sampling instead of
/// searching, until one passes or the ladder ends. Silence is the
/// exception: a window whose `<|nospeech|>` probability is high *and*
/// whose log probability is low is accepted as it is, and the seek loop
/// then [skips](Self::should_skip) it. A decode that needed a temperature
/// above 0.5 also [resets the prompt carry](Self::resets_prompt), so a
/// failure does not feed the next window.
///
/// The ladder is [`decode`](Self::decode), a
/// [`TemperatureLadder`] climbed under these thresholds, a pure
/// orchestration over a decode closure, so the policy is testable without a
/// model. bunsen's default ladder is temperature zero alone: a stream driver
/// re-decoding a window several times is a latency choice its deployment should
/// make, not a default; [`upstream`](Self::upstream) is the full ladder. The
/// Whisper stream driver takes one as its config's `fallback`.
#[derive(Config, Debug, PartialEq)]
pub struct WhisperFallbackConfig {
    /// The temperatures tried in order, and the trajectories each sampling
    /// rung draws.
    #[config(default = "TemperatureLadder::new()")]
    pub ladder: TemperatureLadder,

    /// A decode whose text compresses better than this is a repetition
    /// loop, and fails.
    #[config(default = "Some(2.4)")]
    pub compression_ratio_threshold: Option<f64>,

    /// A decode whose average log probability is below this fails.
    #[config(default = "Some(-1.0)")]
    pub logprob_threshold: Option<f64>,

    /// A window whose `<|nospeech|>` probability is above this, when the
    /// decode also failed the log probability threshold, is silence: not a
    /// failure, and skipped.
    #[config(default = "Some(0.6)")]
    pub no_speech_threshold: Option<f64>,
}

impl WhisperFallbackConfig {
    /// Upstream's defaults: the ladder `0, 0.2, ..., 1.0`.
    pub fn upstream() -> Self {
        Self::new().with_ladder(TemperatureLadder::whisper_upstream())
    }

    /// Whether a decode fails its thresholds and the next temperature
    /// should be tried.
    ///
    /// # Arguments
    /// * `avg_logprob` - the decode's average log probability.
    /// * `compression_ratio` - of its text, when text was available.
    /// * `no_speech_prob` - when probed.
    pub fn needs_fallback(
        &self,
        avg_logprob: f64,
        compression_ratio: Option<f64>,
        no_speech_prob: Option<f64>,
    ) -> bool {
        let mut needs = false;
        if let (Some(threshold), Some(ratio)) =
            (self.compression_ratio_threshold, compression_ratio)
            && ratio > threshold
        {
            needs = true; // too repetitive
        }
        if let Some(threshold) = self.logprob_threshold
            && avg_logprob < threshold
        {
            needs = true; // too improbable
        }
        if let (Some(no_speech_threshold), Some(no_speech), Some(logprob_threshold)) = (
            self.no_speech_threshold,
            no_speech_prob,
            self.logprob_threshold,
        ) && no_speech > no_speech_threshold
            && avg_logprob < logprob_threshold
        {
            needs = false; // silence
        }
        needs
    }

    /// Whether the seek loop skips a window as silence: its no-speech
    /// probability is over the threshold, unless its log probability is
    /// good enough to keep it anyway.
    pub fn should_skip(
        &self,
        no_speech_prob: Option<f64>,
        avg_logprob: f64,
    ) -> bool {
        let (Some(threshold), Some(no_speech)) = (self.no_speech_threshold, no_speech_prob) else {
            return false;
        };
        let mut skip = no_speech > threshold;
        if let Some(logprob_threshold) = self.logprob_threshold
            && avg_logprob > logprob_threshold
        {
            skip = false;
        }
        skip
    }

    /// Whether a decode at `temperature` resets the prompt carry.
    pub fn resets_prompt(temperature: f64) -> bool {
        temperature > 0.5
    }

    /// The config for one rung: its search is the ladder's rung of
    /// `base`'s ([`TemperatureLadder::rung`]); above zero the beam is off and
    /// `best_of` is on, as upstream drops `beam_size` and `patience` for
    /// sampling.
    pub fn rung(
        &self,
        base: &DecodeConfig,
        temperature: f64,
    ) -> DecodeConfig {
        base.clone()
            .with_search(self.ladder.rung(&base.search, temperature))
    }
}

/// Upstream's `compression_ratio`: the text's UTF-8 length over its zlib
/// compressed length. Empty text is zero.
///
/// The compressor is flate2's `zlib-rs` backend at the default level,
/// which bunsen selects in every build. Its lengths track zlib's to within
/// a few bytes, so a loop fails
/// [`WhisperFallbackConfig::compression_ratio_threshold`] as it does
/// upstream.
pub fn compression_ratio(text: &str) -> f64 {
    let bytes = text.as_bytes();
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(bytes).expect("writing to a vector");
    let compressed = encoder.finish().expect("finishing a vector");
    bytes.len() as f64 / compressed.len() as f64
}

impl WhisperFallbackConfig {
    /// Decodes one window up this ladder until a rung passes.
    ///
    /// # Arguments
    /// * `base` - the decode config at temperature zero; each rung derives from
    ///   it.
    /// * `first` - the first rung's result, when the caller already has it (a
    ///   batched decode at temperature zero, say); `None` decodes it.
    /// * `decode` - runs one rung.
    /// * `text_of` - the text of a decode's ids, for the compression ratio;
    ///   `None` when no detokenizer is at hand, which disables that threshold.
    ///
    /// # Returns
    /// The last decode run: the first that passed, or the top rung's.
    pub fn decode(
        &self,
        base: &DecodeConfig,
        first: Option<DecodedTokens>,
        mut decode: impl FnMut(&DecodeConfig) -> DecodedTokens,
        text_of: impl Fn(&[i64]) -> Option<String>,
    ) -> DecodedTokens {
        self.ladder.climb(
            &base.search,
            first,
            |search| decode(&base.clone().with_search(search.clone())),
            |decoded| {
                let ratio = text_of(&decoded.tokens).map(|t| compression_ratio(&t));
                self.needs_fallback(
                    decoded.avg_logprob(),
                    ratio,
                    decoded.no_speech_prob.map(f64::from),
                )
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        kits::support::decoding::SearchConfig,
        support::testing::assert_scalar_close,
    };

    fn decoded(
        n: usize,
        sum_logprob: f32,
        no_speech: Option<f32>,
        temperature: f64,
    ) -> DecodedTokens {
        DecodedTokens {
            tokens: (0..n as i64).collect(),
            sum_logprob,
            no_speech_prob: no_speech,
            temperature,
        }
    }

    /// The default config is temperature zero alone, without `best_of`,
    /// under upstream's three thresholds.
    #[test]
    fn test_defaults() {
        let ours = WhisperFallbackConfig::new();
        assert_eq!(ours.ladder.temperatures, vec![0.0]);
        assert_eq!(ours.compression_ratio_threshold, Some(2.4));
        assert_eq!(ours.logprob_threshold, Some(-1.0));
        assert_eq!(ours.no_speech_threshold, Some(0.6));
        assert_eq!(ours.ladder.best_of, None);
    }

    /// `WhisperFallbackConfig::upstream` climbs upstream's full ladder,
    /// `0, 0.2, ..., 1.0`.
    #[test]
    fn test_upstream() {
        assert_eq!(
            WhisperFallbackConfig::upstream().ladder.temperatures,
            vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        );
    }

    /// Every clause of the failure test, by hand.
    #[test]
    fn test_needs_fallback() {
        let f = WhisperFallbackConfig::new();
        assert!(
            !f.needs_fallback(-0.5, Some(1.2), Some(0.1)),
            "a good decode"
        );
        assert!(
            f.needs_fallback(-0.5, Some(3.0), Some(0.1)),
            "too repetitive"
        );
        assert!(
            f.needs_fallback(-1.5, Some(1.2), Some(0.1)),
            "too improbable"
        );
        assert!(
            f.needs_fallback(-1.5, None, None),
            "no text and no probe still fail on logprob"
        );
        assert!(
            !f.needs_fallback(-1.5, Some(1.2), Some(0.9)),
            "silence is not a failure"
        );
        assert!(
            f.needs_fallback(-0.5, Some(3.0), Some(0.9)),
            "silence excuses logprob, not repetition"
        );

        let off = WhisperFallbackConfig::new()
            .with_compression_ratio_threshold(None)
            .with_logprob_threshold(None);
        assert!(
            !off.needs_fallback(-9.0, Some(9.0), None),
            "no thresholds, no failure"
        );
    }

    /// `should_skip` skips a window only when its no-speech probability is over
    /// the threshold and its log probability is under its own (or that
    /// threshold is off), never an unprobed one; `resets_prompt` holds above
    /// temperature 0.5.
    #[test]
    fn test_should_skip() {
        let f = WhisperFallbackConfig::new();
        assert!(f.should_skip(Some(0.9), -1.5));
        assert!(
            !f.should_skip(Some(0.9), -0.5),
            "good logprob keeps a window"
        );
        assert!(!f.should_skip(Some(0.1), -1.5));
        assert!(!f.should_skip(None, -1.5), "unprobed, never skipped");
        let no_logprob = WhisperFallbackConfig::new().with_logprob_threshold(None);
        assert!(no_logprob.should_skip(Some(0.9), -0.5));
        assert!(WhisperFallbackConfig::resets_prompt(0.6));
        assert!(!WhisperFallbackConfig::resets_prompt(0.5));
    }

    /// Against Python's `zlib.compress`: 38 bytes of `la la ...` to 13, a
    /// sentence to more bytes than it had, nothing to nothing.
    #[test]
    fn test_compression_ratio() {
        let looping = "la la la la la la la la la la la la la";
        let ratio = compression_ratio(looping);
        assert_scalar_close(ratio, 38.0 / 13.0, 0.3);
        assert!(ratio > 2.4, "a loop fails the threshold");
        let sentence = compression_ratio(" We choose to go to the moon.");
        assert!(sentence < 1.0, "{sentence}");
        assert_eq!(compression_ratio(""), 0.0);
    }

    /// Short loops, the hallucination the threshold exists to catch, fail
    /// it in every build, as they do upstream: Python's `zlib.compress`
    /// takes `" Thank you." * 8` from 88 bytes to 22, and `"la " * 20`
    /// from 60 to 14.
    #[test]
    fn test_compression_ratio_fails_short_loops() {
        let thanks = compression_ratio(&" Thank you.".repeat(8));
        assert_scalar_close(thanks, 88.0 / 22.0, 0.3);
        assert!(thanks > 2.4, "{thanks}");
        let la = compression_ratio(&"la ".repeat(20));
        assert_scalar_close(la, 60.0 / 14.0, 0.3);
        assert!(la > 2.4, "{la}");
    }

    /// A rung above zero samples: beam and patience off, best_of on.
    #[test]
    fn test_rung() {
        let base = DecodeConfig::new(vec![1], 0).with_search(
            SearchConfig::new()
                .with_beam_size(5)
                .with_patience(Some(2.0)),
        );
        let f = WhisperFallbackConfig::new()
            .with_ladder(TemperatureLadder::new().with_best_of(Some(3)));
        let zero = f.rung(&base, 0.0).search;
        assert_eq!(
            (
                zero.beam_size,
                zero.patience,
                zero.best_of,
                zero.temperature
            ),
            (5, Some(2.0), None, 0.0)
        );
        let warm = f.rung(&base, 0.4).search;
        assert_eq!(
            (
                warm.beam_size,
                warm.patience,
                warm.best_of,
                warm.temperature
            ),
            (1, None, Some(3), 0.4)
        );
    }

    /// The ladder climbs until the first rung that passes, and that rung
    /// wins.
    #[test]
    fn test_ladder_climbs_to_the_first_pass() {
        let f = WhisperFallbackConfig::upstream();
        let base = DecodeConfig::new(vec![1], 0);

        // Fails at 0 and 0.2 on logprob, passes at 0.4.
        let mut ran = Vec::new();
        let out = f.decode(
            &base,
            None,
            |c| {
                ran.push(c.search.temperature);
                let sum = if c.search.temperature < 0.4 {
                    -20.0
                } else {
                    -1.0
                };
                decoded(4, sum, Some(0.1), c.search.temperature)
            },
            |_| None,
        );
        assert_eq!(ran, vec![0.0, 0.2, 0.4]);
        assert_eq!(out.temperature, 0.4);
    }

    /// A given first result stands in for the first rung, which is not run.
    #[test]
    fn test_ladder_takes_a_given_first_result() {
        let f = WhisperFallbackConfig::upstream();
        let base = DecodeConfig::new(vec![1], 0);

        let mut ran = Vec::new();
        let out = f.decode(
            &base,
            Some(decoded(4, -20.0, Some(0.1), 0.0)),
            |c| {
                ran.push(c.search.temperature);
                decoded(4, -1.0, Some(0.1), c.search.temperature)
            },
            |_| None,
        );
        assert_eq!(ran, vec![0.2]);
        assert_eq!(out.temperature, 0.2);
    }

    /// When every rung fails, the top rung's result is returned.
    #[test]
    fn test_ladder_returns_the_top_rung_when_every_rung_fails() {
        let f = WhisperFallbackConfig::upstream();
        let base = DecodeConfig::new(vec![1], 0);

        let out = f.decode(
            &base,
            None,
            |c| decoded(4, -20.0, Some(0.1), c.search.temperature),
            |_| None,
        );
        assert_eq!(out.temperature, 1.0);
    }

    /// Repetition, seen through the text, fails a rung even with a good log
    /// probability, so a decode that loops at every rung climbs them all.
    #[test]
    fn test_ladder_fails_repetition_through_the_text() {
        let f = WhisperFallbackConfig::upstream();
        let base = DecodeConfig::new(vec![1], 0);

        let mut ran = Vec::new();
        let out = f.decode(
            &base,
            None,
            |c| {
                ran.push(c.search.temperature);
                decoded(4, -0.1, Some(0.1), c.search.temperature)
            },
            |ids| {
                Some(if ids.len() == 4 {
                    "la ".repeat(20)
                } else {
                    "fine".into()
                })
            },
        );
        assert_eq!(out.temperature, 1.0, "the closure loops at every rung");
        assert_eq!(ran.len(), 6);
    }

    /// Silence at temperature zero is accepted as it is, not climbed.
    #[test]
    fn test_ladder_accepts_silence_at_zero() {
        let f = WhisperFallbackConfig::upstream();
        let base = DecodeConfig::new(vec![1], 0);

        let mut ran = Vec::new();
        let _ = f.decode(
            &base,
            None,
            |c| {
                ran.push(c.search.temperature);
                decoded(0, -3.0, Some(0.95), c.search.temperature)
            },
            |_| None,
        );
        assert_eq!(ran, vec![0.0]);
    }
}
