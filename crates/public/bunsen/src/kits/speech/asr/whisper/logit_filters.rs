//! # Logit filters.
//!
//! What a Whisper decode may and may not emit. A
//! [`LogitFilter`] rewrites the last
//! position's logits before the search sees them; a decode applies its
//! filters every step, in order. [`WhisperSpecialIds::default_filters`] is
//! upstream's default pair over a vocabulary ([`SuppressBlank`], then
//! [`SuppressTokens`] over
//! [`WhisperSpecialIds::default_suppress_tokens`]), which a
//! [`WhisperConstruct`](crate::kits::speech::asr::whisper::WhisperConstruct)
//! with a vocabulary supplies; [`ApplyTimestampRules`] is the timestamp
//! grammar the stream driver appends when timestamps are on; and
//! [`RestrictToLanguages`] is language detection. A filter is an injected
//! object, so a caller's own rule is one more implementor, set with
//! [`with_logit_filters`](crate::kits::speech::asr::whisper::driver::WhisperStreamDriver::with_logit_filters).

use alloc::sync::Arc;
use core::{
    fmt::Debug,
    ops::Range,
};

use burn::{
    Tensor,
    prelude::{
        Bool,
        TensorData,
    },
};

use crate::{
    kits::{
        speech::asr::whisper::driver::WhisperSpecialIds,
        support::{
            decoding::{
                LogitFilter,
                SuppressTokens,
                suppress,
            },
            tokens::TiktokenRanks,
        },
    },
    ops::reduce::{
        logsumexp_rows,
        max_rows,
    },
};

/// Never opens a transcript with a space or with nothing: at the first
/// sampled position, suppresses the blank token and `<|endoftext|>`.
#[derive(Debug, Clone)]
pub struct SuppressBlank {
    ids: Vec<i64>,
}

impl SuppressBlank {
    /// # Arguments
    /// * `blank` - the id of the single-space token.
    /// * `eot` - `<|endoftext|>`.
    pub fn new(
        blank: i64,
        eot: i64,
    ) -> Self {
        Self {
            ids: vec![blank, eot],
        }
    }
}

impl LogitFilter for SuppressBlank {
    fn apply(
        &self,
        logits: Tensor<2>,
        tokens: &[Vec<i64>],
        prompt_len: usize,
    ) -> Tensor<2> {
        if tokens.first().is_some_and(|t| t.len() == prompt_len) {
            suppress(logits, &self.ids)
        } else {
            logits
        }
    }
}

impl WhisperSpecialIds {
    /// Upstream's default suppress list: the non-speech tokens, the control
    /// tokens a decode must never emit, and `<|nospeech|>`, whose probability
    /// is read separately.
    pub fn default_suppress_tokens(
        &self,
        ranks: &TiktokenRanks,
    ) -> Vec<i64> {
        let mut all = ranks.non_speech_tokens();
        all.extend([
            self.transcribe,
            self.translate,
            self.sot,
            self.sot_prev,
            self.sot_lm,
            self.no_speech,
        ]);
        all.sort_unstable();
        all.dedup();
        all
    }
}

impl WhisperSpecialIds {
    /// The two filters upstream applies by default, in its order.
    ///
    /// # Panics
    /// If the vocabulary has no single-space token, which no Whisper vocabulary
    /// lacks.
    pub fn default_filters(
        &self,
        ranks: &TiktokenRanks,
    ) -> Vec<Arc<dyn LogitFilter>> {
        let blank = ranks
            .blank_token()
            .expect("the vocabulary has a space token");
        vec![
            Arc::new(SuppressBlank::new(blank, self.eot)),
            Arc::new(SuppressTokens::new(self.default_suppress_tokens(ranks))),
        ]
    }
}

/// Sets, per row, the id ranges `ranges[row]` to `-inf`.
fn suppress_rows(
    logits: Tensor<2>,
    ranges: &[Vec<Range<usize>>],
) -> Tensor<2> {
    let [rows, vocab] = logits.dims();
    if ranges.iter().all(|r| r.is_empty()) {
        return logits;
    }
    let mut mask = vec![false; rows * vocab];
    for (row, ranges) in ranges.iter().enumerate() {
        for range in ranges {
            let (a, b) = (range.start.min(vocab), range.end.min(vocab));
            mask[row * vocab + a..row * vocab + b].fill(true);
        }
    }
    let mask: Tensor<2, Bool> =
        Tensor::from_data(TensorData::new(mask, [rows, vocab]), &logits.device());
    logits.mask_fill(mask, f32::NEG_INFINITY)
}

/// Upstream's `ApplyTimestampRules`: the grammar of timestamp tokens.
///
/// Over the sampled history of a row: timestamps come in pairs (a start,
/// text, an end) except that a single timestamp may end the transcript;
/// they never decrease, and a segment is never empty; the first sampled
/// token is a timestamp, no later than `max_initial_timestamp_index`; and
/// `<|notimestamps|>` is never emitted. Over the logits: when the
/// probability mass on timestamps as a whole exceeds that of the likeliest
/// text token, only a timestamp may follow.
#[derive(Debug, Clone)]
pub struct ApplyTimestampRules {
    eot: i64,
    no_timestamps: i64,
    timestamp_begin: i64,
    max_initial_timestamp_index: Option<usize>,
}

impl ApplyTimestampRules {
    /// # Arguments
    /// * `ids` - the token layout.
    /// * `max_initial_timestamp_index` - the latest index the first timestamp
    ///   may have; upstream's default is one second, index 50.
    pub fn new(
        ids: &WhisperSpecialIds,
        max_initial_timestamp_index: Option<usize>,
    ) -> Self {
        Self {
            eot: ids.eot,
            no_timestamps: ids.no_timestamps,
            timestamp_begin: ids.timestamp_begin,
            max_initial_timestamp_index,
        }
    }

    /// The id ranges the history `sampled` (the row's tokens after the
    /// prompt) forbids next: every clause but the probability one, as a
    /// pure function.
    ///
    /// # Arguments
    /// * `sampled` - the tokens sampled so far in this row.
    /// * `first` - whether this is the first sampled position.
    pub fn forbidden(
        &self,
        sampled: &[i64],
        first: bool,
    ) -> Vec<Range<usize>> {
        let tb = self.timestamp_begin;
        let is_ts = |t: i64| t >= tb;
        let n = sampled.len();
        let mut out = Vec::with_capacity(4);

        // <|notimestamps|> is handled by the prompt, never sampled.
        let nt = self.no_timestamps as usize;
        out.push(nt..nt + 1);

        // Timestamps come in pairs, except directly before EOT.
        let last_was_timestamp = n >= 1 && is_ts(sampled[n - 1]);
        let penultimate_was_timestamp = n < 2 || is_ts(sampled[n - 2]);
        if last_was_timestamp {
            if penultimate_was_timestamp {
                // Has to be non-timestamp.
                out.push(tb as usize..usize::MAX);
            } else {
                // Cannot be normal text.
                out.push(0..self.eot as usize);
            }
        }

        // Timestamps never decrease, and a segment is never empty.
        if let Some(&last) = sampled.iter().rev().find(|&&t| is_ts(t)) {
            let timestamp_last = if last_was_timestamp && !penultimate_was_timestamp {
                last
            } else {
                last + 1
            };
            out.push(tb as usize..timestamp_last as usize);
        }

        // The first sampled token is a timestamp, and not a late one.
        if first {
            out.push(0..tb as usize);
            if let Some(max) = self.max_initial_timestamp_index {
                let last_allowed = tb as usize + max;
                out.push(last_allowed + 1..usize::MAX);
            }
        }

        out
    }
}

impl LogitFilter for ApplyTimestampRules {
    fn apply(
        &self,
        logits: Tensor<2>,
        tokens: &[Vec<i64>],
        prompt_len: usize,
    ) -> Tensor<2> {
        let [rows, vocab] = logits.dims();
        let ranges: Vec<Vec<Range<usize>>> = tokens
            .iter()
            .map(|t| self.forbidden(&t[prompt_len..], t.len() == prompt_len))
            .collect();
        let logits = suppress_rows(logits, &ranges);

        // If the probability mass on timestamps beats every text token,
        // sample a timestamp.
        let tb = (self.timestamp_begin as usize).min(vocab);
        if tb == 0 || tb == vocab {
            return logits;
        }
        // log p(timestamps) > max log p(text) is the same comparison on the
        // logits: the log softmax subtracts one normalizer from both sides.
        let timestamp_logprob =
            logsumexp_rows(logits.clone().slice_dim(1, tb as isize..vocab as isize));
        let max_text_logprob = max_rows(logits.clone().slice_dim(1, 0..tb as isize));
        // Compared on the host: a Bool tensor's storage differs by
        // backend, and two floats per row are nothing to move.
        let timestamp_logprob: Vec<f32> = timestamp_logprob
            .into_data()
            .try_into_vec_as::<f32>()
            .unwrap();
        let max_text_logprob: Vec<f32> = max_text_logprob
            .into_data()
            .try_into_vec_as::<f32>()
            .unwrap();
        let prefer: Vec<bool> = timestamp_logprob
            .iter()
            .zip(&max_text_logprob)
            .map(|(ts, text)| ts > text)
            .collect();

        let ranges: Vec<Vec<Range<usize>>> = (0..rows)
            .map(|row| {
                if prefer[row] {
                    core::iter::once(0..tb).collect()
                } else {
                    Vec::new()
                }
            })
            .collect();
        suppress_rows(logits, &ranges)
    }
}

/// Language detection: nothing but the language block may be chosen.
///
/// Upstream's `detect_language` is one decoder step over
/// `<|startoftranscript|>` with every other id masked; as a filter over a
/// one-token decode it is the same step.
#[derive(Debug, Clone)]
pub struct RestrictToLanguages {
    begin: usize,
    count: usize,
}

impl RestrictToLanguages {
    /// # Panics
    /// If the layout has no language block.
    pub fn new(ids: &WhisperSpecialIds) -> Self {
        assert!(
            ids.is_multilingual(),
            "an English-only layout has no languages to detect"
        );
        Self {
            begin: ids.language_begin as usize,
            count: ids.num_languages,
        }
    }
}

impl LogitFilter for RestrictToLanguages {
    fn apply(
        &self,
        logits: Tensor<2>,
        tokens: &[Vec<i64>],
        _prompt_len: usize,
    ) -> Tensor<2> {
        let ranges = vec![vec![0..self.begin, self.begin + self.count..usize::MAX]; tokens.len()];
        suppress_rows(logits, &ranges)
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Device;

    use super::*;
    use crate::support::testing::{
        cpu_device,
        tensor_to_vec_as,
    };

    fn logits(
        rows: &[&[f32]],
        device: &Device,
    ) -> Tensor<2> {
        let vocab = rows[0].len();
        let flat: Vec<f32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
        Tensor::from_data(TensorData::new(flat, [rows.len(), vocab]), device)
    }

    fn to_rows(t: Tensor<2>) -> Vec<Vec<f32>> {
        let [rows, vocab] = t.dims();
        let flat = tensor_to_vec_as::<f32, _>(&t);
        flat.chunks(vocab).map(|c| c.to_vec()).collect::<Vec<_>>()[..rows].to_vec()
    }

    /// `SuppressTokens` keeps its ids sorted and deduplicated, and masks each
    /// in-vocabulary one to negative infinity in every row, ignoring ids
    /// outside the vocabulary.
    #[test]
    fn test_suppress_tokens() {
        let device = cpu_device();

        let filter = SuppressTokens::new([3, 1, 3, 99, -1]);
        assert_eq!(filter.ids(), &[-1, 1, 3, 99], "sorted, deduplicated");

        let out = to_rows(LogitFilter::apply(
            &filter,
            logits(
                &[&[0.0, 1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0, 9.0]],
                &device,
            ),
            &[vec![7], vec![7]],
            1,
        ));
        assert_eq!(
            out[0],
            vec![0.0, f32::NEG_INFINITY, 2.0, f32::NEG_INFINITY, 4.0]
        );
        assert_eq!(
            out[1],
            vec![5.0, f32::NEG_INFINITY, 7.0, f32::NEG_INFINITY, 9.0]
        );
    }

    /// A small layout for the timestamp grammar: eot 5, no_timestamps 13,
    /// timestamps from 14; a vocabulary of 20 leaves six timestamp ids.
    fn layout() -> WhisperSpecialIds {
        WhisperSpecialIds::try_new(5, 1).unwrap()
    }

    const NEG: f32 = f32::NEG_INFINITY;

    /// Every clause of the history rules, by hand, with no model in the
    /// loop.
    #[test]
    fn test_timestamp_rules_over_history() {
        let ids = layout();
        let (eot, nt, tb) = (
            ids.eot as usize,
            ids.no_timestamps as usize,
            ids.timestamp_begin,
        );
        assert_eq!((eot, nt, tb), (5, 13, 14));
        let rules = ApplyTimestampRules::new(&ids, Some(2));
        let ts = |i: i64| tb + i;

        // First position: only a timestamp, no later than index 2.
        assert_eq!(
            rules.forbidden(&[], true),
            vec![nt..nt + 1, 0..tb as usize, (tb as usize + 3)..usize::MAX]
        );
        // No cap.
        assert_eq!(
            ApplyTimestampRules::new(&ids, None).forbidden(&[], true),
            vec![nt..nt + 1, 0..tb as usize]
        );

        // After a lone opening timestamp: must be non-timestamp, and later
        // timestamps must exceed it (the segment is never empty).
        assert_eq!(
            rules.forbidden(&[ts(1)], false),
            vec![
                nt..nt + 1,
                tb as usize..usize::MAX,
                tb as usize..ts(2) as usize
            ]
        );

        // Text after the opening: anything but a timestamp before ts(2).
        assert_eq!(
            rules.forbidden(&[ts(1), 3], false),
            vec![nt..nt + 1, tb as usize..ts(2) as usize]
        );

        // A closing timestamp: no text may follow (a timestamp or eot), and
        // the next start may equal the close.
        assert_eq!(
            rules.forbidden(&[ts(1), 3, ts(4)], false),
            vec![nt..nt + 1, 0..eot, tb as usize..ts(4) as usize]
        );

        // A pair of timestamps just closed and reopened: text only, and
        // strictly increasing from here.
        assert_eq!(
            rules.forbidden(&[ts(1), 3, ts(4), ts(4)], false),
            vec![
                nt..nt + 1,
                tb as usize..usize::MAX,
                tb as usize..ts(5) as usize
            ]
        );

        // Text with no timestamp yet (a prompted continuation): only
        // <|notimestamps|> is out.
        assert_eq!(rules.forbidden(&[3, 4], false), vec![nt..nt + 1]);
    }

    /// The probability clause, on tensors: when the timestamp mass beats
    /// the best text token the text goes, row by row.
    #[test]
    fn test_timestamp_rules_probability_clause() {
        let device = cpu_device();

        let ids = layout();
        let rules = ApplyTimestampRules::new(&ids, None);
        let (nt, tb) = (ids.no_timestamps as usize, ids.timestamp_begin as usize);
        let vocab = 20;
        // Row 0: one strong text token; timestamps weak. Row 1: text flat
        // and weak, timestamps each modest but six of them: their sum
        // wins. Both rows are mid-transcript with a text token last, so
        // only <|notimestamps|> and the first timestamp (already used, and
        // a segment is never empty) are forbidden by history.
        let mut row0 = vec![0.0f32; vocab];
        row0[3] = 8.0;
        let mut row1 = vec![0.0f32; vocab];
        for t in tb..vocab {
            row1[t] = 1.0;
        }
        let rows: Vec<&[f32]> = vec![&row0, &row1];
        let out = to_rows(LogitFilter::apply(
            &rules,
            logits(&rows, &device),
            &[vec![9, tb as i64, 3], vec![9, tb as i64, 3]],
            1,
        ));

        assert_eq!(out[0][nt], NEG, "<|notimestamps|> always");
        assert_eq!(out[0][tb], NEG, "before the last timestamp + 1");
        assert_eq!(out[0][3], 8.0, "row 0 keeps its text");
        assert_eq!(out[0][tb + 1], 0.0);

        assert!(
            out[1][..tb].iter().all(|&v| v == NEG),
            "row 1 loses all text: {:?}",
            out[1]
        );
        assert_eq!(out[1][tb + 1], 1.0);
        assert_eq!(out[1][tb], NEG, "history still applies");
    }

    /// Detection leaves only the language block standing.
    #[test]
    fn test_restrict_to_languages() {
        let device = cpu_device();

        let ids = WhisperSpecialIds::try_new(5, 3).unwrap();
        let filter = RestrictToLanguages::new(&ids);
        let vocab = ids.n_vocab();
        let row: Vec<f32> = (0..vocab).map(|i| i as f32).collect();
        let out = to_rows(LogitFilter::apply(
            &filter,
            logits(&[&row], &device),
            &[vec![6]],
            1,
        ));
        let begin = ids.language_begin as usize;
        for (i, v) in out[0].iter().enumerate() {
            if (begin..begin + 3).contains(&i) {
                assert_eq!(*v, i as f32);
            } else {
                assert_eq!(*v, NEG, "id {i}");
            }
        }
    }

    /// `RestrictToLanguages` panics on a vocabulary without a language block
    /// (the `.en` size).
    #[test]
    #[should_panic(expected = "no languages to detect")]
    fn test_restrict_to_languages_needs_a_block() {
        let _ = RestrictToLanguages::new(&WhisperSpecialIds::from_vocab_size(51864).unwrap());
    }

    /// The derivation on a toy vocabulary: exact matches for the symbols,
    /// the longest token prefix for a music symbol.
    #[test]
    fn test_non_speech_from_ranks() {
        // ranks: 0 "a", 1 "(", 2 " (", 3 " -", 4 "\xe2\x99" (the prefix the
        // music symbols share), 5 " ", 6 "<<", 7 "\xe2\x99\xaa" (a whole
        // note).
        let ranks = TiktokenRanks::parse(
            "YQ== 0\nKA== 1\nICg= 2\nIC0= 3\n4pk= 4\nIA== 5\nPDw= 6\n4pmq 7\n",
        )
        .unwrap();
        assert_eq!(ranks.blank_token(), Some(5));
        // "(" and " (" exactly; " -" exactly; "<<" exactly; the whole note
        // exactly, and every other music symbol by its shared prefix. With
        // a leading space none of the music symbols has a token prefix
        // beyond the space itself, so their first token is the blank, 5 —
        // as upstream's `encode(" ♭")[0]` would be in such a vocabulary.
        assert_eq!(ranks.non_speech_tokens(), vec![1, 2, 3, 4, 5, 6, 7]);
    }

    /// Only at the first sampled position: once anything has been sampled,
    /// the blank and the stop token are allowed again.
    #[test]
    fn test_suppress_blank() {
        let device = cpu_device();

        let filter = SuppressBlank::new(2, 4);
        let first = to_rows(LogitFilter::apply(
            &filter,
            logits(&[&[0.0, 1.0, 2.0, 3.0, 4.0]], &device),
            &[vec![9, 9]],
            2,
        ));
        assert_eq!(
            first[0],
            vec![0.0, 1.0, f32::NEG_INFINITY, 3.0, f32::NEG_INFINITY]
        );

        let later = to_rows(LogitFilter::apply(
            &filter,
            logits(&[&[0.0, 1.0, 2.0, 3.0, 4.0]], &device),
            &[vec![9, 9, 1]],
            2,
        ));
        assert_eq!(later[0], vec![0.0, 1.0, 2.0, 3.0, 4.0]);
    }
}
