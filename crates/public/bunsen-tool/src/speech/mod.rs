//! Speech, as `bunsen-tool speech` runs it: one command group per task, each
//! over its module, [`asr`](crate::asr) or [`tts`](crate::tts).
//!
//! - [`SpeechCommandGroup`]: `speech <transcribe|diarize|speak|probe>`.
//!   - `speech transcribe <run|live|list|fetch|presets|inspect|prefabs>`:
//!     speech to text, with a preset or a family's model
//!     ([`AsrCommandGroup`](crate::asr::AsrCommandGroup)).
//!   - `speech diarize <run|live|list|fetch>`: who spoke when
//!     ([`AsrDiarizeCommandGroup`](crate::asr::AsrDiarizeCommandGroup)).
//!   - `speech speak <run|voices|list|fetch|collect-voice|build-voice|clone>`:
//!     text to speech ([`TtsCommandGroup`](crate::tts::TtsCommandGroup)).
//!   - `speech probe --family F hf:org/repo`: a catalog extension for a Hub
//!     repo's speech model ([`SpeechProbeCommand`]).

mod speech_command_group;
mod speech_probe;

pub use speech_command_group::*;
pub use speech_probe::*;
