//! The `presets` command group.

use bunsen::errors::BunsenResult;

use super::{
    asr_presets_fetch::AsrPresetsFetchCommand,
    asr_presets_list::AsrPresetsListCommand,
    asr_presets_show::AsrPresetsShowCommand,
};

/// The presets' commands; `list` when none is named.
#[derive(clap::Args, Debug)]
pub struct AsrPresetsCommandGroup {
    #[command(subcommand)]
    action: Option<AsrPresetsSubCommand>,
}

#[derive(clap::Subcommand, Debug)]
enum AsrPresetsSubCommand {
    /// List the presets: what each is for, and the model each runs.
    ///
    /// Each preset's model is listed for files and for the microphone, as
    /// it is chosen on the device.
    List(AsrPresetsListCommand),

    /// Show presets: each recipe, as the `bunsen-tool asr family` command it
    /// runs.
    Show(AsrPresetsShowCommand),

    /// Bring every file the named presets run into the weights cache.
    ///
    /// That is both recipes' models, and the VAD where a recipe finds speech
    /// regions.
    Fetch(AsrPresetsFetchCommand),
}

impl AsrPresetsCommandGroup {
    pub fn run(&self) -> BunsenResult<()> {
        match &self.action {
            None => AsrPresetsListCommand::default().run(),
            Some(AsrPresetsSubCommand::List(list)) => list.run(),
            Some(AsrPresetsSubCommand::Show(show)) => show.run(),
            Some(AsrPresetsSubCommand::Fetch(fetch)) => fetch.run(),
        }
    }
}
