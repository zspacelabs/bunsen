//! `bunsen-tool speech speak`: the command group.

mod speech_speak_build_voice;
mod speech_speak_clone;
mod speech_speak_collect_voice;
mod speech_speak_run;
mod speech_speak_voices;

pub use speech_speak_build_voice::*;
pub use speech_speak_clone::*;
pub use speech_speak_collect_voice::*;
pub use speech_speak_run::*;
pub use speech_speak_voices::*;

mod command_group;

pub use command_group::*;
