//! [`SpeechFormat`]: `--format`, the form a speech command prints in.

/// The form a speech command prints its turns or statements in on stdout:
/// `--format` on `speech transcribe run | live` and `speech diarize run |
/// live`.
#[derive(clap::ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpeechFormat {
    /// Text lines.
    #[default]
    Text,

    /// JSON, an object per line.
    Json,

    /// NIST RTTM, a `SPEAKER` line per turn.
    Rttm,
}
