//! `tts fetch`.

use bunsen::errors::BunsenResult;
use bunsen_app::{
    cache::WeightsCacheArgs,
    logging::{
        LogArgs,
        LogPolicy,
    },
};
use log::LevelFilter;

use crate::{
    support::ModelFitArgs,
    tts::{
        TtsFamily,
        choose_tts_model,
    },
};

/// Fetches checkpoints into the weights cache.
///
/// Each name chooses as `tts run --model` does, held to the device a run
/// would load it on: a name of several builds the one that fits, a build too
/// large for it refused (`--ignore-fit` fetches it anyway).
#[derive(clap::Args, Debug)]
pub struct TtsFetchCommand {
    #[clap(flatten)]
    logging: LogArgs,

    #[clap(flatten)]
    cache: WeightsCacheArgs,

    #[clap(flatten)]
    fit: ModelFitArgs,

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
        self.logging
            .init(LogPolicy::new(LevelFilter::Info, LevelFilter::Info))?;
        let cache = self.cache.init()?;
        let fit = self.fit.fit()?;
        for name in &self.names {
            let (model, family) = choose_tts_model(
                std::slice::from_ref(name),
                &Default::default(),
                self.family,
                fit,
            )?;
            let (id, parts) = family.fetch(&model, &cache)?;
            println!("{id}:");
            for (key, path) in parts {
                println!("  {key}: {}", path.display());
            }
        }
        Ok(())
    }
}
