//! Who spoke when, as `bunsen-tool speech diarize` runs it: NVIDIA's
//! Sortformer ([`bunsen::kits::speech::diarization::sortformer`]) over audio
//! files or the microphone.
//!
//! - [`SpeechDiarizeTask`]: the checkpoints `--model` chooses among,
//!   Sortformer's builds.
//! - [`SpeechDiarizeCommandGroup`]: the `speech diarize` command tree, `speech
//!   diarize <run|live|list|fetch>`; [`DiarizerArgs`], the diarizer and its
//!   presets, which `speech transcribe` takes too for its speakers
//!   ([`SpeakerArgs`]).

mod diarize_command_group;
mod diarize_task;

pub use diarize_command_group::*;
pub use diarize_task::*;
