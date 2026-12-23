//! Text to speech, as `bunsen-tool speech speak` runs it: every TTS family's
//! checkpoints ([`TtsFamily`]: ZONOS3-Mini, Qwen3-TTS and Caramel-2) through
//! the shared [TTS driver](bunsen::kits::speech::tts::driver).
//!
//! - [`SpeechSpeakCommandGroup`]: the `speech speak` command tree, `speech
//!   speak <run|voices|list|fetch|collect-voice|build-voice|clone>`.
//! - [`TtsModelArgs`]: the flags that choose and load a checkpoint;
//!   [`TtsFamilyArgs`], the flags one family alone takes (Qwen3-TTS's
//!   [`TtsPredictorArgs`], Caramel's [`TtsFlowArgs`]), refused for another;
//!   [`TtsAnnotationArgs`] and [`TtsVoiceOutArgs`], a cloned voice's reference
//!   and its file.
//! - [`SpeechSpeakTask`]: the checkpoints `--model` and the selection flags
//!   choose among, every family's builds, or one family's (`--family`).

mod family;
#[cfg(feature = "live")]
mod playback;
mod speak_command_group;
#[cfg(feature = "live")]
mod stream_playback;
mod tts_flow_args;
mod tts_sampling_args;
mod tts_select;
mod tts_voice_args;

pub use family::*;
#[cfg(feature = "live")]
pub use playback::*;
pub use speak_command_group::*;
#[cfg(feature = "live")]
pub use stream_playback::*;
pub use tts_flow_args::*;
pub use tts_sampling_args::*;
pub use tts_select::*;
pub use tts_voice_args::*;
