//! The `speech transcribe` command group.

use bunsen::errors::BunsenResult;

#[cfg(feature = "live")]
use super::speech_transcribe_live::SpeechTranscribeLiveCommand;
use super::{
    speech_transcribe_inspect::SpeechTranscribeInspectCommand,
    speech_transcribe_run::SpeechTranscribeRunCommand,
    *,
};
use crate::{
    speech::transcribe::SpeechTranscribeTask,
    support::{
        ModelFetchCommand,
        ModelListCommand,
    },
};

/// `bunsen-tool speech transcribe`'s commands: `run` and `live` transcribe
/// with a preset (`--preset NAME`, a model chosen by what it is for) or a
/// family's model (`--family <parakeet|qwen3-asr|voxtral|whisper>`), `list`
/// and `fetch` the models, `presets <list|show|fetch>` the presets, and
/// `inspect` a Whisper checkpoint.
#[derive(clap::Args, Debug)]
pub struct SpeechTranscribeCommandGroup {
    #[clap(subcommand)]
    command: SpeechTranscribeSubCommand,
}

#[derive(clap::Subcommand, Debug)]
pub(super) enum SpeechTranscribeSubCommand {
    /// Transcribe audio files, with a preset or a family's model.
    ///
    /// The preset, chosen by what it is for, is `en` by default.
    Run(Box<SpeechTranscribeRunCommand>),

    /// Transcribe the microphone, as it speaks, with a preset or a family's
    /// model.
    #[cfg(feature = "live")]
    Live(Box<SpeechTranscribeLiveCommand>),

    /// List the models `--model` can name, their licences and files.
    ///
    /// Each file is marked with whether it is cached.
    List(ModelListCommand<SpeechTranscribeTask>),

    /// Bring every file of the named models into the weights cache.
    Fetch(ModelFetchCommand<SpeechTranscribeTask>),

    /// The presets: what each is for, and what it runs.
    Presets(SpeechTranscribePresetsCommandGroup),

    /// Scan a Whisper checkpoint and check it against its stated geometry.
    Inspect(SpeechTranscribeInspectCommand),
}

impl SpeechTranscribeCommandGroup {
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            SpeechTranscribeSubCommand::Run(cmd) => cmd.run(),
            #[cfg(feature = "live")]
            SpeechTranscribeSubCommand::Live(cmd) => cmd.run(),
            SpeechTranscribeSubCommand::List(cmd) => cmd.run(),
            SpeechTranscribeSubCommand::Fetch(cmd) => cmd.run(),
            SpeechTranscribeSubCommand::Presets(cmd) => cmd.run(),
            SpeechTranscribeSubCommand::Inspect(cmd) => cmd.run(),
        }
    }
}
