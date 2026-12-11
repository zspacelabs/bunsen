//! Speech, as `bunsen-tool speech` runs it: one command group per task, each
//! over its module, [`asr`](crate::asr) or [`tts`](crate::tts).
//!
//! - [`SpeechCommandGroup`]: `speech <transcribe|diarize|speak>`.
//!   - `speech transcribe <run|live|list|fetch|presets|inspect|prefabs>`:
//!     speech to text, with a preset or a family's model
//!     ([`AsrCommandGroup`](crate::asr::AsrCommandGroup)).
//!   - `speech diarize <run|live|list|fetch>`: who spoke when
//!     ([`AsrDiarizeCommandGroup`](crate::asr::AsrDiarizeCommandGroup)).
//!   - `speech speak <run|voices|list|fetch|collect-voice|build-voice|clone>`:
//!     text to speech ([`TtsCommandGroup`](crate::tts::TtsCommandGroup)).

mod speech_command_group;

pub use speech_command_group::*;
