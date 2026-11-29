//! Testing support for ASR engines: [`stream_offline`], a clip through a
//! driver's stream, and [`check_streams_through_the_core`], what every engine
//! owes the streaming core under the offline policy.

use alloc::vec::Vec;

use crate::{
    kits::speech::asr::driver::{
        AsrEngine,
        AsrStreamContext,
        AsrStreamDriver,
        LevelPolicy,
        StreamClock,
        TranscriptEvent,
    },
    support::testing::expect_variant,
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
        .new_context(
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
pub fn check_streams_through_the_core<E: AsrEngine>(
    driver: &AsrStreamDriver<E>,
    samples: &[f32],
    piece: usize,
) -> (Vec<TranscriptEvent>, AsrStreamContext<E>) {
    let (events, stream) = stream_offline(driver, samples, piece);
    let clip = samples.len() as f64 / driver.sample_rate() as f64;
    let mut end = 0.0;
    for event in &events {
        expect_variant!(let TranscriptEvent::Committed(segment) = event);
        assert!(
            segment.start >= end && segment.end >= segment.start,
            "in order: {segment:?} after {end}"
        );
        assert!(
            segment.end <= clip + 1e-9,
            "inside the {clip} s clip: {segment:?}"
        );
        assert_eq!(
            segment.text,
            driver.engine().text(&segment.tokens).expect("the text"),
            "the segment spells its tokens"
        );
        end = segment.end;
    }
    (events, stream)
}
