use crate::kits::speech::diarization::SpeakerTurn;

/// Asserts two diarizations are the same turns: as many, each the same
/// speaker, its start and end within `abs` seconds.
///
/// # Panics
/// When they differ; the message names `what` and the first differing turn.
#[track_caller]
pub fn assert_turns_close(
    got: &[SpeakerTurn],
    want: &[SpeakerTurn],
    abs: f64,
    what: &str,
) {
    assert_eq!(got.len(), want.len(), "{what}: {got:?} != {want:?}");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.speaker == w.speaker
                && (g.start - w.start).abs() <= abs
                && (g.end - w.end).abs() <= abs,
            "{what}: turn {k}, {g:?} != {w:?} (within {abs})"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(
        speaker: usize,
        start: f64,
        end: f64,
    ) -> SpeakerTurn {
        SpeakerTurn {
            speaker,
            start,
            end,
        }
    }

    /// `assert_turns_close` passes turns of the same speaker whose times differ
    /// within the tolerance.
    #[test]
    fn test_turns_close() {
        assert_turns_close(&[turn(0, 0.0, 1.0)], &[turn(0, 1e-6, 1.0)], 1e-5, "toy");
    }

    /// `assert_turns_close` panics on a turn of another speaker, naming the
    /// label and the turn.
    #[test]
    #[should_panic(expected = "toy: turn 0")]
    fn test_turns_close_refuses_another_speaker() {
        assert_turns_close(&[turn(1, 0.0, 1.0)], &[turn(0, 0.0, 1.0)], 1e-5, "toy");
    }
}
