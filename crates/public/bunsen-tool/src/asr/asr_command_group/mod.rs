//! `bunsen-tool speech transcribe` and `speech diarize`: the command groups.

mod asr_construct_args;
mod asr_kit_fetch;
mod asr_kit_list;
#[cfg(feature = "live")]
mod asr_live;
#[cfg(feature = "live")]
mod asr_live_io;
mod asr_transcribe;
mod asr_transcribe_fetch;
mod asr_transcribe_io;
mod asr_transcribe_list;
mod asr_whisper_inspect;
mod asr_whisper_prefabs;
mod diarize_command_group;
mod presets_command_group;

pub use asr_construct_args::*;
pub use asr_kit_fetch::*;
pub use asr_kit_list::*;
#[cfg(feature = "live")]
pub use asr_live::*;
#[cfg(feature = "live")]
pub use asr_live_io::*;
pub use asr_transcribe::*;
pub use asr_transcribe_fetch::*;
pub use asr_transcribe_io::*;
pub use asr_transcribe_list::*;
pub use asr_whisper_inspect::*;
pub use asr_whisper_prefabs::*;
pub use diarize_command_group::*;
pub use presets_command_group::*;

#[cfg(test)]
mod tests;

mod command_group;

pub use command_group::*;
