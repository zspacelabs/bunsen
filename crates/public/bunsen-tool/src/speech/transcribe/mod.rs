//! Speech to text, as `bunsen-tool speech transcribe` runs it.
//!
//! - [`AsrConstruct`] and [`AsrConstructConfig`]: presets, a model chosen by
//!   what it is for (the task, the speech, the latency) rather than by which
//!   model does it, resolved from a table (`asr_construct.yml`) to a family's
//!   checkpoint.
//! - [`AsrFamily`]: the model families, and loading a model with its info card;
//!   [`SpeechTranscribeTask`], what `list` and `fetch` choose among. Each
//!   family's module ([`parakeet`], [`qwen3_asr`], [`voxtral`], [`whisper`])
//!   builds its [`Driver`] and transcribes through it; [`stream()`] streams a
//!   recording through a driver, with voice activity and speakers when asked
//!   (and with `live`, a `Stream` is one live stream's context).
//! - [`Transcript`]: a transcript as the outputs carry it, its words, segments
//!   and speaker turns.
//! - [`publish`]: where a transcript, or a diarization, goes (stdout, a file, a
//!   webhook, an MQTT broker), and in which form (text, JSON lines, RTTM).
//! - [`SpeechTranscribeCommandGroup`]: the `speech transcribe` command tree.

mod construct;
mod driver;
mod family;
pub mod parakeet;
pub mod publish;
pub mod qwen3_asr;
mod stream;
mod transcribe_command_group;
mod transcript;
pub mod voxtral;
pub mod whisper;

pub use construct::*;
pub use driver::*;
pub use family::*;
pub use stream::*;
pub use transcribe_command_group::*;
pub use transcript::*;
