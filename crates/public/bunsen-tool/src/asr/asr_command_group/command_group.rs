//! The `speech transcribe` command group.

use bunsen::errors::BunsenResult;

#[cfg(feature = "live")]
use super::asr_live::AsrLiveCommand;
use super::{
    asr_transcribe::AsrTranscribeCommand,
    asr_transcribe_fetch::AsrTranscribeFetchCommand,
    asr_transcribe_list::AsrTranscribeListCommand,
    asr_whisper_inspect::AsrWhisperInspectCommand,
    asr_whisper_prefabs::AsrWhisperPrefabsCommand,
    *,
};

/// `bunsen-tool speech transcribe`'s commands: `run` and `live` transcribe
/// with a preset (`--preset NAME`, a model chosen by what it is for) or a
/// family's model (`--family <parakeet|qwen3-asr|voxtral|whisper>`), `list`
/// and `fetch` the models, `presets <list|show|fetch>` the presets, and
/// `inspect` and `prefabs` Whisper's checkpoints and geometries.
#[derive(clap::Args, Debug)]
pub struct AsrCommandGroup {
    #[clap(subcommand)]
    command: AsrSubCommand,
}

#[derive(clap::Subcommand, Debug)]
pub(super) enum AsrSubCommand {
    /// Transcribe audio files, with a preset or a family's model.
    ///
    /// The preset, chosen by what it is for, is `en` by default.
    Run(Box<AsrTranscribeCommand>),

    /// Transcribe the microphone, as it speaks, with a preset or a family's
    /// model.
    #[cfg(feature = "live")]
    Live(Box<AsrLiveCommand>),

    /// List the models `--model` can name, their licences and files.
    ///
    /// Each file is marked with whether it is cached.
    List(AsrTranscribeListCommand),

    /// Bring every file of the named models into the weights cache.
    Fetch(AsrTranscribeFetchCommand),

    /// The presets: what each is for, and what it runs.
    Presets(AsrPresetsCommandGroup),

    /// Scan a Whisper checkpoint and check it against its prefab.
    Inspect(AsrWhisperInspectCommand),

    /// List Whisper's prefabs: the geometries, without weights.
    Prefabs(AsrWhisperPrefabsCommand),
}

impl AsrCommandGroup {
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            AsrSubCommand::Run(cmd) => cmd.run(),
            #[cfg(feature = "live")]
            AsrSubCommand::Live(cmd) => cmd.run(),
            AsrSubCommand::List(cmd) => cmd.run(),
            AsrSubCommand::Fetch(cmd) => cmd.run(),
            AsrSubCommand::Presets(cmd) => cmd.run(),
            AsrSubCommand::Inspect(cmd) => cmd.run(),
            AsrSubCommand::Prefabs(cmd) => cmd.run(),
        }
    }
}
