//! Speech, as `bunsen-tool speech` runs it: one module per task, each with its
//! command group.
//!
//! - [`SpeechCommandGroup`]: `speech <transcribe|diarize|speak|probe>`.
//!   - [`transcribe`]: `speech transcribe
//!     <run|live|list|fetch|presets|inspect>`, speech to text, with a preset or
//!     a family's model
//!     ([`SpeechTranscribeCommandGroup`](transcribe::SpeechTranscribeCommandGroup)).
//!   - [`diarize`]: `speech diarize <run|live|list|fetch>`, who spoke when
//!     ([`SpeechDiarizeCommandGroup`](diarize::SpeechDiarizeCommandGroup)).
//!   - [`speak`]: `speech speak
//!     <run|voices|list|fetch|collect-voice|build-voice|clone>`, text to speech
//!     ([`SpeechSpeakCommandGroup`](speak::SpeechSpeakCommandGroup)).
//!   - `speech probe --family F hf:org/repo`: a catalog extension for a Hub
//!     repo's speech model ([`SpeechProbeCommand`]).
//! - [`SpeechFormat`]: `--format`, the form transcribe and diarize print in.

pub mod diarize;
pub mod speak;
pub mod transcribe;

mod speech_command_group;
mod speech_format;
mod speech_probe;

pub use speech_command_group::*;
pub use speech_format::*;
pub use speech_probe::*;
