//! `speech speak fetch`.

use bunsen::errors::BunsenResult;

use crate::{
    support::FetchArgs,
    tts::{
        TtsFamily,
        choose_tts_model,
    },
};

/// Fetches checkpoints into the weights cache.
///
/// Each name chooses as `speech speak run --model` does, held to the device a
/// run would load it on: a name of several builds the one that fits, a build
/// too large for it refused (`--ignore-fit` fetches it anyway).
#[derive(clap::Args, Debug)]
pub struct TtsFetchCommand {
    #[clap(flatten)]
    fetch: FetchArgs,

    /// The family the names are chosen among.
    ///
    /// Every family's builds, when omitted. Needed for a provider ref
    /// (`hf:org/repo`).
    #[arg(long, value_enum)]
    family: Option<TtsFamily>,

    /// Checkpoint names, as `--model` takes them (`list` shows them).
    #[arg(required = true)]
    names: Vec<String>,
}

impl TtsFetchCommand {
    pub fn run(&self) -> BunsenResult<()> {
        self.fetch.run(&self.names, |name, fit, cache| {
            let (model, family) =
                choose_tts_model(&[name.to_string()], &Default::default(), self.family, fit)?;
            family.kit()?.fetch(&model, cache)
        })
    }
}
