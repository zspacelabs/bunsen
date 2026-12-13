//! `bunsen-tool speech transcribe`: the command group.

mod asr_construct_args;
mod presets_command_group;
mod speech_transcribe_inspect;
#[cfg(feature = "live")]
mod speech_transcribe_live;
#[cfg(feature = "live")]
mod speech_transcribe_live_io;
mod speech_transcribe_run;
mod speech_transcribe_run_io;

pub use asr_construct_args::*;
pub use presets_command_group::*;
pub use speech_transcribe_inspect::*;
#[cfg(feature = "live")]
pub use speech_transcribe_live::*;
#[cfg(feature = "live")]
pub use speech_transcribe_live_io::*;
pub use speech_transcribe_run::*;
pub use speech_transcribe_run_io::*;

#[cfg(test)]
mod tests;

mod command_group;

pub use command_group::*;
