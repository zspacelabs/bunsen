//! `bunsen-tool speech diarize`: the command group.

mod diarize_args;
#[cfg(feature = "live")]
mod speech_diarize_live;
mod speech_diarize_run;
mod support;

pub use diarize_args::*;
#[cfg(feature = "live")]
pub use speech_diarize_live::*;
pub use speech_diarize_run::*;
pub use support::load_diarizer;

#[cfg(test)]
mod tests;

mod command_group;

pub use command_group::*;
