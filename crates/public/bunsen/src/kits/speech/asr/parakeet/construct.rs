//! A loaded Parakeet model, with what it needs to transcribe.
use burn::{
    Tensor,
    tensor::Device,
};
use serde::{
    Deserialize,
    Serialize,
};

use super::{
    ParakeetFrontEnd,
    ParakeetFrontEndConfig,
    ParakeetTdt,
    ParakeetVocabulary,
    TdtGreedyDecoderConfig,
    TdtHypothesis,
};
use crate::{
    burner::module::ModuleInit,
    data::catalog::presets::PresetSelection,
    errors::BunsenResult,
};

/// How a Parakeet pretrained transcribes a stream: the config its lookup's
/// patch sets (`{window_seconds: 20}`). It has one known policy, this
/// default, so no named presets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParakeetPolicy {
    /// The longest window, in seconds, that the
    /// [`ParakeetEngine`](super::driver::ParakeetEngine) decodes at once.
    pub window_seconds: f64,
}

impl Default for ParakeetPolicy {
    fn default() -> Self {
        Self {
            window_seconds: 60.0,
        }
    }
}

/// A Parakeet TDT model, its front end, and its vocabulary: what a
/// pretrained loads to, and everything a transcription needs.
///
/// [`default_parakeet_factory`](super::pretrained::default_parakeet_factory)
/// builds one from a name.
#[derive(Debug)]
pub struct ParakeetConstruct {
    /// The model.
    pub model: ParakeetTdt,

    /// The feature extractor the model was trained behind.
    pub front_end: ParakeetFrontEnd,

    /// The pieces the model's token ids spell.
    pub vocab: ParakeetVocabulary,

    /// How the transducer is decoded.
    pub decoder: TdtGreedyDecoderConfig,

    /// How it transcribes a stream: what its presets resolved to.
    pub policy: ParakeetPolicy,

    /// The presets applied, and the lookup's patch.
    pub presets: PresetSelection,
}

/// One transcribed item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParakeetTranscript {
    /// The decode: tokens, and the encoder frames they were emitted at.
    pub hypothesis: TdtHypothesis,

    /// The text the tokens spell.
    pub text: String,
}

/// A word of a transcript, and when it was spoken.
#[derive(Clone, Debug, PartialEq)]
pub struct TimedWord {
    /// The word, with any punctuation its pieces carry.
    pub text: String,

    /// When its first token was emitted, in seconds.
    pub start: f64,

    /// When its last token's duration ends, in seconds.
    pub end: f64,
}

impl ParakeetTranscript {
    /// The transcript's words, timed by the encoder frames their tokens were
    /// emitted at.
    ///
    /// A word begins at a piece that begins with the word mark (`▁`), and
    /// takes every following piece that does not; special pieces are
    /// skipped. It starts at its first token's frame and ends where its last
    /// token's duration (at least one frame) ends; `frame_seconds` is
    /// [`ParakeetConstruct::frame_seconds`].
    ///
    /// # Errors
    /// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource)
    /// if a token is outside `vocab`.
    pub fn words(
        &self,
        vocab: &ParakeetVocabulary,
        frame_seconds: f64,
    ) -> BunsenResult<Vec<TimedWord>> {
        let h = &self.hypothesis;
        let mut words: Vec<TimedWord> = Vec::new();
        for (k, &token) in h.tokens.iter().enumerate() {
            if vocab.is_special(token) {
                continue;
            }
            let piece = vocab.transcript(&[token])?;
            let start = h.frames[k] as f64 * frame_seconds;
            let end = (h.frames[k] + h.durations[k].max(1)) as f64 * frame_seconds;
            let begins = vocab
                .piece(token)
                .is_some_and(|p| p.starts_with(super::PARAKEET_WORD_MARK));
            match words.last_mut() {
                Some(word) if !begins => {
                    word.text.push_str(&piece);
                    word.end = end;
                }
                _ => words.push(TimedWord {
                    text: piece,
                    start,
                    end,
                }),
            }
        }
        Ok(words)
    }
}

impl ParakeetConstruct {
    /// A construct of `model` and `vocab`, behind the default front end.
    ///
    /// # Errors
    /// As [`ParakeetFrontEndConfig`]'s `try_init`.
    pub fn new(
        model: ParakeetTdt,
        vocab: ParakeetVocabulary,
        device: &Device,
    ) -> BunsenResult<Self> {
        Ok(Self {
            model,
            front_end: ParakeetFrontEndConfig::new().try_init(device)?,
            vocab,
            policy: ParakeetPolicy::default(),
            decoder: TdtGreedyDecoderConfig::new(),
            presets: PresetSelection::default(),
        })
    }

    /// Sets the policy, and the presets that resolved it.
    pub fn with_policy(
        mut self,
        policy: ParakeetPolicy,
        presets: PresetSelection,
    ) -> Self {
        self.policy = policy;
        self.presets = presets;
        self
    }

    /// The duration of one encoder frame, in seconds: the front end's hop
    /// times the encoder's subsampling.
    pub fn frame_seconds(&self) -> f64 {
        use super::{
            ParakeetFrontEndMeta,
            ParakeetTdtMeta,
        };
        (self.front_end.hop() * self.model.subsampling_factor()) as f64
            / self.front_end.sample_rate() as f64
    }

    /// The encoder frame, in samples: the front end's hop times the encoder's
    /// subsampling.
    pub fn frame_samples(&self) -> usize {
        use super::{
            ParakeetFrontEndMeta,
            ParakeetTdtMeta,
        };
        self.front_end.hop() * self.model.subsampling_factor()
    }

    /// Transcribes a batch of waveforms with the greedy decoder.
    ///
    /// # Arguments
    /// * `waveforms` - `[batch, samples]`, mono, at the front end's sample
    ///   rate.
    /// * `lengths` - each item's valid sample count; `None` means every item
    ///   fills `samples`.
    ///
    /// # Errors
    /// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource)
    /// if a decoded token is outside the vocabulary.
    pub fn transcribe(
        &self,
        waveforms: Tensor<2>,
        lengths: Option<&[usize]>,
    ) -> BunsenResult<Vec<ParakeetTranscript>> {
        let (features, frames) = self.front_end.forward(waveforms, lengths);
        let (encoded, frames) = self.model.encode(features, Some(&frames));
        self.decoder
            .decode(&self.model, encoded, &frames)
            .into_iter()
            .map(|hypothesis| {
                let text = self.vocab.transcript(&hypothesis.tokens)?;
                Ok(ParakeetTranscript { hypothesis, text })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ParakeetTranscript::words` groups pieces into words at each word mark,
    /// timed from the first piece's frame to the last piece's frame plus its
    /// duration, with special pieces adding no text.
    #[test]
    fn test_words() {
        let vocab = ParakeetVocabulary::new(
            [
                "<unk>",
                "\u{2581}the",
                "\u{2581}mo",
                "on",
                ".",
                "\u{2581}why",
            ]
            .map(String::from)
            .to_vec(),
        );
        let transcript = ParakeetTranscript {
            hypothesis: TdtHypothesis {
                tokens: vec![1, 0, 2, 3, 4, 5],
                frames: vec![3, 4, 5, 6, 6, 10],
                durations: vec![2, 1, 1, 0, 2, 4],
            },
            text: "the moon. why".into(),
        };
        let words = transcript.words(&vocab, 0.08).unwrap();
        let summary: Vec<(String, f64, f64)> = words
            .iter()
            .map(|w| {
                (
                    w.text.clone(),
                    (w.start * 100.0).round(),
                    (w.end * 100.0).round(),
                )
            })
            .collect();
        assert_eq!(
            summary,
            [
                ("the".to_string(), 24.0, 40.0),
                ("moon.".to_string(), 40.0, 64.0),
                ("why".to_string(), 80.0, 112.0),
            ]
        );
    }
}
