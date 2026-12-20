//! The `speech transcribe presets` command group.

use bunsen::errors::BunsenResult;

use super::{
    speech_transcribe_presets_fetch::SpeechTranscribePresetsFetchCommand,
    speech_transcribe_presets_list::SpeechTranscribePresetsListCommand,
    speech_transcribe_presets_show::SpeechTranscribePresetsShowCommand,
};

/// The presets' commands; `list` when none is named.
#[derive(clap::Args, Debug)]
pub struct SpeechTranscribePresetsCommandGroup {
    #[command(subcommand)]
    action: Option<SpeechTranscribePresetsSubCommand>,
}

#[derive(clap::Subcommand, Debug)]
enum SpeechTranscribePresetsSubCommand {
    /// List the presets: what each is for, and the model each runs.
    ///
    /// Each preset's model is listed for files and for the microphone, as
    /// it is chosen on the device.
    List(SpeechTranscribePresetsListCommand),

    /// Show presets: each recipe, as the `--family` command it runs.
    Show(SpeechTranscribePresetsShowCommand),

    /// Bring every file the named presets run into the weights cache.
    ///
    /// That is both recipes' models, and the VAD where a recipe finds speech
    /// regions.
    Fetch(SpeechTranscribePresetsFetchCommand),
}

impl SpeechTranscribePresetsCommandGroup {
    pub fn run(&self) -> BunsenResult<()> {
        match &self.action {
            None => SpeechTranscribePresetsListCommand::default().run(),
            Some(SpeechTranscribePresetsSubCommand::List(list)) => list.run(),
            Some(SpeechTranscribePresetsSubCommand::Show(show)) => show.run(),
            Some(SpeechTranscribePresetsSubCommand::Fetch(fetch)) => fetch.run(),
        }
    }
}
