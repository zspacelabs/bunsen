//! `speech transcribe presets`: the command group.

mod speech_transcribe_presets_fetch;
mod speech_transcribe_presets_list;
mod speech_transcribe_presets_show;

pub use speech_transcribe_presets_fetch::*;
pub use speech_transcribe_presets_list::*;
pub use speech_transcribe_presets_show::*;

mod command_group;

pub use command_group::*;
