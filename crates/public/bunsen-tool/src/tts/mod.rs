//! Text to speech, as `bunsen-tool speech speak` runs it: every TTS family's
//! checkpoints ([`TtsFamily`]: ZONOS3-Mini and Qwen3-TTS) through the shared
//! [TTS driver](bunsen::kits::speech::tts::driver).
//!
//! - [`TtsCommandGroup`]: the `tts` command tree, `tts
//!   <run|voices|list|fetch|collect-voice|build-voice|clone>`.
//! - [`TtsModelArgs`]: the flags that choose and load a checkpoint;
//!   [`TtsAnnotationArgs`] and [`TtsVoiceOutArgs`], a cloned voice's reference
//!   and its file.
//! - [`choose_tts_model`]: the checkpoint `--model` and the selection flags
//!   choose among every family's builds ([`tts_menu`]), or one family's
//!   (`--family`).

mod family;
#[cfg(feature = "live")]
mod playback;
#[cfg(feature = "live")]
mod stream_playback;
mod tts_command_group;
mod tts_select;
mod tts_voice_args;

pub use family::*;
#[cfg(feature = "live")]
pub use playback::*;
#[cfg(feature = "live")]
pub use stream_playback::*;
pub use tts_command_group::*;
pub use tts_select::*;
pub use tts_voice_args::*;
