//! Testing support for ASR engines: [`stream_offline`], a clip through a
//! driver's stream; [`assert_streams_through_the_core`], what every engine
//! owes the streaming core under the offline policy; and [`TranscriptMatcher`],
//! a stream's events clause by clause.

use alloc::{
    boxed::Box,
    format,
    string::String,
    vec::Vec,
};

use googletest::{
    description::Description,
    matcher::{
        Matcher,
        MatcherBase,
        MatcherResult,
    },
};

use crate::{
    kits::speech::asr::driver::{
        AsrEngine,
        AsrStreamContext,
        AsrStreamDriver,
        LevelPolicy,
        StreamClock,
        TranscriptEvent,
        TranscriptSegment,
    },
    support::testing::matching::assert_summarized,
};

/// Streams `samples` through a new context of `driver`, `piece` samples a
/// write, then ends it: every event the stream gave, in order, and the
/// finished stream.
///
/// # Panics
/// When a call fails, or the stream is not finished at the end.
#[track_caller]
pub fn stream_offline<E: AsrEngine>(
    driver: &AsrStreamDriver<E>,
    samples: &[f32],
    piece: usize,
) -> (Vec<TranscriptEvent>, AsrStreamContext<E>) {
    let mut stream = driver
        .try_new_context(
            StreamClock::uniform(driver.sample_rate()),
            LevelPolicy::PerWindow,
        )
        .expect("a stream");
    let mut events = Vec::new();
    for part in samples.chunks(piece) {
        events.extend(stream.write_read(part).expect("a write"));
    }
    events.extend(stream.end_read().expect("the end"));
    assert!(stream.is_finished(), "the stream is finished at its end");
    (events, stream)
}

/// Streams `samples` as [`stream_offline`] does, through a driver under the
/// offline policy, and checks what every engine owes the core: only commits,
/// in order and inside the clip, each spelling its own tokens. Returns the
/// events and the stream, for the caller's own checks.
///
/// # Panics
/// As [`stream_offline`], and when an event breaks one of these.
#[track_caller]
pub fn assert_streams_through_the_core<E: AsrEngine>(
    driver: &AsrStreamDriver<E>,
    samples: &[f32],
    piece: usize,
) -> (Vec<TranscriptEvent>, AsrStreamContext<E>) {
    let (events, stream) = stream_offline(driver, samples, piece);
    let clip = samples.len() as f64 / driver.sample_rate() as f64;
    TranscriptMatcher::new()
        .only_commits()
        .in_order()
        .within(0.0, clip)
        .text_by(|tokens| driver.engine().text(tokens).expect("the text"))
        .assert(&events);
    (events, stream)
}

/// The committed segments of `events`, in order.
pub fn committed(events: &[TranscriptEvent]) -> Vec<TranscriptSegment> {
    events
        .iter()
        .filter(|e| e.is_committed())
        .map(|e| e.segment().clone())
        .collect()
}

/// Each event's segment's tokens, in order.
pub fn event_tokens(events: &[TranscriptEvent]) -> Vec<Vec<i64>> {
    events.iter().map(|e| e.segment().tokens.clone()).collect()
}

/// A check over a stream's events, clause by clause.
type TranscriptClause<'a> = Box<dyn Fn(&[TranscriptEvent]) -> Option<String> + Send + Sync + 'a>;

/// A matcher on a stream's [`TranscriptEvent`]s, built fluently: only
/// commits, how many, in order, inside a span, the tokens, the text, the same
/// stream as another. A check reports every clause that missed.
///
/// It is a googletest [`Matcher`] on `&[TranscriptEvent]`, so it composes
/// with googletest's matchers. Its [`assert`](Self::assert) summarizes the
/// stream, where `assert_that!` prints its every event.
///
/// ```
/// use bunsen::kits::speech::asr::driver::{
///     TranscriptEvent,
///     TranscriptSegment,
///     testing::TranscriptMatcher,
/// };
///
/// let segment = TranscriptSegment {
///     start: 0.0,
///     end: 1.0,
///     tokens: vec![4, 5],
///     text: None,
///     speaker: None,
/// };
/// let events = vec![TranscriptEvent::Committed(segment)];
/// TranscriptMatcher::new()
///     .only_commits()
///     .segments(1)
///     .in_order()
///     .within(0.0, 2.0)
///     .tokens(vec![vec![4, 5]])
///     .assert(&events);
/// ```
#[derive(Default)]
pub struct TranscriptMatcher<'a> {
    what: Option<String>,
    clauses: Vec<(String, TranscriptClause<'a>)>,
}

impl<'a> TranscriptMatcher<'a> {
    /// A matcher with no clauses.
    pub fn new() -> Self {
        Self::default()
    }

    /// Names the stream in the failure message.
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
        check: impl Fn(&[TranscriptEvent]) -> Option<String> + Send + Sync + 'a,
    ) -> Self {
        self.clauses.push((describe, Box::new(check)));
        self
    }

    /// Every event is a commit.
    pub fn only_commits(self) -> Self {
        self.clause("only commits".into(), |events| {
            events
                .iter()
                .position(|e| !e.is_committed())
                .map(|k| format!("event {k} is not a commit: {:?}", events[k]))
        })
    }

    /// There are `n` events.
    pub fn segments(
        self,
        n: usize,
    ) -> Self {
        self.clause(format!("{n} events"), move |events| {
            (events.len() != n).then(|| format!("{} events, not {n}", events.len()))
        })
    }

    /// Each segment starts at or after the last one's end, and ends at or
    /// after its own start.
    pub fn in_order(self) -> Self {
        self.clause("segments in order".into(), |events| {
            let mut end = f64::NEG_INFINITY;
            for (k, e) in events.iter().enumerate() {
                let s = e.segment();
                if s.start < end || s.end < s.start {
                    return Some(format!(
                        "segment {k} ({}..{}) out of order after {end}",
                        s.start, s.end
                    ));
                }
                end = s.end;
            }
            None
        })
    }

    /// Every segment lies inside `start..=end`, in seconds on the stream's
    /// clock (to `1e-9`).
    pub fn within(
        self,
        start: f64,
        end: f64,
    ) -> Self {
        self.clause(format!("segments inside {start}..={end}"), move |events| {
            events.iter().enumerate().find_map(|(k, e)| {
                let s = e.segment();
                (s.start < start - 1e-9 || s.end > end + 1e-9).then(|| {
                    format!(
                        "segment {k} ({}..{}) outside {start}..={end}",
                        s.start, s.end
                    )
                })
            })
        })
    }

    /// The segments' tokens are `expected`; a miss names the first differing
    /// segment and token.
    pub fn tokens(
        self,
        expected: Vec<Vec<i64>>,
    ) -> Self {
        self.clause("the expected tokens".into(), move |events| {
            let got = event_tokens(events);
            if got.len() != expected.len() {
                return Some(format!(
                    "{} segments of tokens, not {}",
                    got.len(),
                    expected.len()
                ));
            }
            got.iter()
                .zip(&expected)
                .enumerate()
                .find_map(|(k, (g, w))| {
                    if g == w {
                        return None;
                    }
                    let t = g
                        .iter()
                        .zip(w)
                        .position(|(a, b)| a != b)
                        .unwrap_or(g.len().min(w.len()));
                    Some(format!(
                        "segment {k}, token {t}: {:?} where {:?} was expected",
                        g.get(t),
                        w.get(t)
                    ))
                })
        })
    }

    /// Each segment's text is what `text` spells its tokens as.
    pub fn text_by(
        self,
        text: impl Fn(&[i64]) -> Option<String> + Send + Sync + 'a,
    ) -> Self {
        self.clause("each segment spells its tokens".into(), move |events| {
            events.iter().enumerate().find_map(|(k, e)| {
                let s = e.segment();
                let want = text(&s.tokens);
                (s.text != want)
                    .then(|| format!("segment {k}'s text {:?}, its tokens spell {want:?}", s.text))
            })
        })
    }

    /// The events are `expected`'s, one for one, times included.
    pub fn same_as(
        self,
        expected: Vec<TranscriptEvent>,
    ) -> Self {
        self.clause("the same stream".into(), move |events| {
            if events.len() != expected.len() {
                return Some(format!("{} events, not {}", events.len(), expected.len()));
            }
            events
                .iter()
                .zip(&expected)
                .position(|(a, b)| a != b)
                .map(|k| format!("event {k}: {:?}, not {:?}", events[k], expected[k]))
        })
    }

    /// Every clause's miss, in order.
    pub fn misses(
        &self,
        events: &[TranscriptEvent],
    ) -> Vec<String> {
        self.clauses
            .iter()
            .filter_map(|(_, check)| check(events))
            .collect()
    }

    /// Asserts the events match.
    ///
    /// # Panics
    /// When any clause misses. The message names the stream
    /// ([`named`](Self::named)), lists the clauses, counts the events and
    /// lists every miss.
    #[track_caller]
    pub fn assert(
        &self,
        events: &[TranscriptEvent],
    ) {
        let commits = events.iter().filter(|e| e.is_committed()).count();
        assert_summarized(
            self.what.as_deref().unwrap_or("the stream"),
            events,
            &format!("{} events, {commits} of them commits", events.len()),
            self,
        );
    }
}

impl MatcherBase for TranscriptMatcher<'_> {}

impl<'e> Matcher<&'e [TranscriptEvent]> for TranscriptMatcher<'_> {
    fn matches(
        &self,
        actual: &'e [TranscriptEvent],
    ) -> MatcherResult {
        self.misses(actual).is_empty().into()
    }

    fn describe(
        &self,
        matcher_result: MatcherResult,
    ) -> Description {
        let head = match matcher_result {
            MatcherResult::Match => "is a stream with",
            MatcherResult::NoMatch => "is not a stream with",
        };
        Description::new().text(head).nested(
            self.clauses
                .iter()
                .map(|(what, _)| what.clone())
                .collect::<Description>()
                .bullet_list(),
        )
    }

    fn explain_match(
        &self,
        actual: &'e [TranscriptEvent],
    ) -> Description {
        let misses = self.misses(actual);
        if misses.is_empty() {
            return "which matches every clause".into();
        }
        Description::new()
            .text("which misses")
            .nested(misses.into_iter().collect::<Description>().bullet_list())
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    fn event(
        start: f64,
        end: f64,
        tokens: Vec<i64>,
    ) -> TranscriptEvent {
        TranscriptEvent::Committed(TranscriptSegment {
            start,
            end,
            tokens,
            text: None,
            speaker: None,
        })
    }

    /// A check lists every clause that missed; a token miss names the
    /// segment and the token.
    #[test]
    fn test_transcript_matcher_lists_every_miss() {
        let events = vec![event(0.0, 2.0, vec![4, 5]), event(1.0, 3.0, vec![6])];
        let misses = TranscriptMatcher::new()
            .in_order()
            .within(0.0, 2.5)
            .tokens(vec![vec![4, 7], vec![6]])
            .misses(&events);
        assert_eq!(misses.len(), 3, "{misses:?}");
        assert!(misses[2].contains("segment 0, token 1"), "{misses:?}");
    }
}
