use crate::kits::speech::asr::driver::SpeakerLabel;

/// A span of transcript with its place in media time.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptSegment {
    /// Media time of the segment's start, in seconds, through the stream's
    /// clock.
    pub start: f64,

    /// Media time of the segment's end, in seconds.
    pub end: f64,

    /// The ids the decode produced for this span, prompt and stop token
    /// excluded.
    pub tokens: Vec<i64>,

    /// The text of the text tokens, when the driver has a detokenizer.
    pub text: Option<String>,

    /// Who spoke it, when the driver has a diarizer
    /// ([`try_with_speakers`](crate::kits::speech::asr::driver::AsrStreamDriver::try_with_speakers)).
    pub speaker: Option<SpeakerLabel>,
}

/// A tagged transcript emission.
#[derive(Debug, Clone, PartialEq)]
pub enum TranscriptEvent {
    /// Final. Will never be revised.
    Committed(TranscriptSegment),

    /// Provisional. Covers all audio since the last commit, and replaces the
    /// previous draft whole.
    Draft(TranscriptSegment),
}

impl TranscriptEvent {
    /// The segment, whichever variant carries it.
    pub fn segment(&self) -> &TranscriptSegment {
        match self {
            Self::Committed(s) | Self::Draft(s) => s,
        }
    }

    /// Whether this is final.
    pub fn is_committed(&self) -> bool {
        matches!(self, Self::Committed(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `TranscriptEvent::is_committed` tells `Committed` from `Draft`, and
    /// `segment` returns the segment of either.
    #[test]
    fn test_segment_accessors() {
        let segment = TranscriptSegment {
            start: 1.0,
            end: 2.0,
            tokens: vec![1, 2],
            text: None,
            speaker: None,
        };
        let committed = TranscriptEvent::Committed(segment.clone());
        let draft = TranscriptEvent::Draft(segment.clone());

        assert!(committed.is_committed());
        assert!(!draft.is_committed());
        assert_eq!(committed.segment(), &segment);
        assert_eq!(draft.segment(), &segment);
    }
}
