//! Testing support for TTS drivers: [`check_stream_is_synthesis`], the check
//! every engine's driver passes, that streaming a request is synthesizing it;
//! and [`AudioMatcher`], a clip's samples clause by clause.

use alloc::{
    boxed::Box,
    format,
    string::String,
    vec::Vec,
};
use core::{
    fmt::Write,
    ops::Range,
};

use crate::{
    kits::speech::tts::driver::{
        TtsChunkPolicy,
        TtsDriver,
        TtsEngine,
        TtsRequest,
        TtsSpeech,
    },
    support::testing::matching::{
        Description,
        Matcher,
    },
};

/// Streams `request` through `driver`, in chunks as large as the driver
/// makes them and then one at a time, and checks each stream is the
/// synthesis: the same takes, and samples within `abs` of the synthesis's.
/// Returns the synthesis, for the caller's own checks.
///
/// # Panics
/// When a call fails, or a stream differs from the synthesis.
#[track_caller]
pub fn check_stream_is_synthesis<E: TtsEngine>(
    driver: &TtsDriver<E>,
    request: &TtsRequest,
    abs: f32,
) -> TtsSpeech {
    let whole = driver.synthesize(request).expect("the synthesis");
    for chunks in [TtsChunkPolicy::new(), TtsChunkPolicy::new().with_max(1)] {
        let mut stream = driver.stream(request, chunks).expect("the stream");
        let streamed = TtsSpeech::from_stream(&mut stream).expect("the streamed speech");
        assert_eq!(streamed.takes, whole.takes, "{chunks:?}: the takes");
        AudioMatcher::new()
            .named(format!("{chunks:?}"))
            .close_to(&whole.samples, abs)
            .assert(&streamed.samples);
    }
    whole
}

/// A check over a clip's samples.
type AudioClause = Box<dyn Fn(&[f32]) -> Option<String> + Send + Sync>;

/// A matcher on a clip's samples, built fluently: how many, finite, its peak,
/// close to another clip, silent over a range. A check reports every clause
/// that missed.
///
/// ```
/// use bunsen::kits::speech::tts::driver::testing::AudioMatcher;
///
/// let clip = [0.0f32, 0.0, 0.5, -0.25];
/// AudioMatcher::new()
///     .samples(4)
///     .finite()
///     .peak_at_most(0.5)
///     .silent(0..2)
///     .close_to(&[0.0, 0.0, 0.5, -0.2], 0.1)
///     .assert(&clip);
/// ```
#[derive(Default)]
pub struct AudioMatcher {
    what: Option<String>,
    clauses: Vec<(String, AudioClause)>,
}

impl AudioMatcher {
    /// A matcher with no clauses.
    pub fn new() -> Self {
        Self::default()
    }

    /// Names the clip in the failure message.
    pub fn named(
        mut self,
        what: impl Into<String>,
    ) -> Self {
        self.what = Some(what.into());
        self
    }

    fn clause(
        mut self,
        describe: String,
        check: impl Fn(&[f32]) -> Option<String> + Send + Sync + 'static,
    ) -> Self {
        self.clauses.push((describe, Box::new(check)));
        self
    }

    /// There are `n` samples.
    pub fn samples(
        self,
        n: usize,
    ) -> Self {
        self.clause(format!("{n} samples"), move |s| {
            (s.len() != n).then(|| format!("{} samples, not {n}", s.len()))
        })
    }

    /// Every sample is finite.
    pub fn finite(self) -> Self {
        self.clause("finite samples".into(), |s| {
            s.iter()
                .position(|x| !x.is_finite())
                .map(|k| format!("sample {k} is {}", s[k]))
        })
    }

    /// No sample's magnitude is over `peak`.
    pub fn peak_at_most(
        self,
        peak: f32,
    ) -> Self {
        self.clause(format!("a peak of at most {peak}"), move |s| {
            s.iter()
                .position(|x| x.abs() > peak)
                .map(|k| format!("sample {k} is {}, over {peak}", s[k]))
        })
    }

    /// Every sample's magnitude is under `limit`.
    pub fn peak_below(
        self,
        limit: f32,
    ) -> Self {
        self.clause(format!("a peak below {limit}"), move |s| {
            s.iter()
                .position(|x| x.abs() >= limit)
                .map(|k| format!("sample {k} is {}, not below {limit}", s[k]))
        })
    }

    /// The samples are `expected`'s, one for one, each within `abs`.
    pub fn close_to(
        self,
        expected: &[f32],
        abs: f32,
    ) -> Self {
        let expected = expected.to_vec();
        self.clause(format!("within {abs} of a reference clip"), move |s| {
            if s.len() != expected.len() {
                return Some(format!(
                    "{} samples, not the reference's {}",
                    s.len(),
                    expected.len()
                ));
            }
            s.iter()
                .zip(&expected)
                .position(|(a, b)| (a - b).abs() > abs || a.is_nan() != b.is_nan())
                .map(|k| format!("sample {k}: {} against {}", s[k], expected[k]))
        })
    }

    /// The samples in `range` are all zero.
    pub fn silent(
        self,
        range: Range<usize>,
    ) -> Self {
        self.clause(format!("silent over {range:?}"), move |s| {
            match s.get(range.clone()) {
                None => Some(format!("{} samples, no {range:?}", s.len())),
                Some(part) => part
                    .iter()
                    .position(|&x| x != 0.0)
                    .map(|k| format!("sample {} is {}, not silent", range.start + k, part[k])),
            }
        })
    }

    /// Every clause's miss, in order.
    pub fn misses(
        &self,
        samples: &[f32],
    ) -> Vec<String> {
        self.clauses
            .iter()
            .filter_map(|(_, check)| check(samples))
            .collect()
    }

    /// Asserts the samples match.
    ///
    /// # Panics
    /// When any clause misses; the message lists every miss.
    #[track_caller]
    pub fn assert(
        &self,
        samples: &[f32],
    ) {
        let misses = self.misses(samples);
        if !misses.is_empty() {
            panic!(
                "{}: {}",
                self.what.as_deref().unwrap_or("the clip"),
                misses.join("; ")
            );
        }
    }
}

impl Matcher<[f32]> for AudioMatcher {
    fn matches(
        &self,
        actual: &[f32],
    ) -> bool {
        self.misses(actual).is_empty()
    }

    fn describe(
        &self,
        d: &mut Description,
    ) {
        let parts: Vec<&str> = self.clauses.iter().map(|(what, _)| what.as_str()).collect();
        let _ = write!(d, "a clip of {}", parts.join(", "));
    }

    fn describe_mismatch(
        &self,
        actual: &[f32],
        d: &mut Description,
    ) {
        let _ = write!(d, "{}", self.misses(actual).join("; "));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A check lists every clause that missed, not the first.
    #[test]
    fn test_audio_matcher_lists_every_miss() {
        let misses = AudioMatcher::new()
            .samples(3)
            .peak_at_most(0.5)
            .silent(0..1)
            .misses(&[0.25, 0.75]);
        assert_eq!(misses.len(), 3, "{misses:?}");
    }
}
