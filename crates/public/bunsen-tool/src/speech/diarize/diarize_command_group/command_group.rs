//! The `speech diarize` command group.

use bunsen::errors::BunsenResult;

#[cfg(feature = "live")]
use super::speech_diarize_live::SpeechDiarizeLiveCommand;
use super::speech_diarize_run::SpeechDiarizeRunCommand;
use crate::{
    speech::diarize::SpeechDiarizeTask,
    support::{
        ModelFetchCommand,
        ModelListCommand,
    },
};

/// The diarizer's commands.
#[derive(clap::Args, Debug)]
pub struct SpeechDiarizeCommandGroup {
    #[command(subcommand)]
    action: SpeechDiarizeSubCommand,
}

#[derive(clap::Subcommand, Debug)]
enum SpeechDiarizeSubCommand {
    /// List the models `--model` can name, their licences and files.
    ///
    /// Each file is marked with whether it is cached.
    List(ModelListCommand<SpeechDiarizeTask>),

    /// Bring every file of the named models into the weights cache.
    Fetch(ModelFetchCommand<SpeechDiarizeTask>),

    /// Diarize audio files: each one's speaker turns.
    Run(SpeechDiarizeRunCommand),

    /// Diarize the microphone: each speaker turn as it closes.
    #[cfg(feature = "live")]
    Live(SpeechDiarizeLiveCommand),
}

impl SpeechDiarizeCommandGroup {
    pub fn run(&self) -> BunsenResult<()> {
        match &self.action {
            SpeechDiarizeSubCommand::List(list) => list.run(),
            SpeechDiarizeSubCommand::Fetch(fetch) => fetch.run(),
            SpeechDiarizeSubCommand::Run(run) => run.run(),
            #[cfg(feature = "live")]
            SpeechDiarizeSubCommand::Live(live) => live.run(),
        }
    }
}
