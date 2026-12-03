//! `chat fetch`.

use bunsen::errors::BunsenResult;
use bunsen_app::{
    cache::WeightsCacheArgs,
    logging::{
        LevelFilter,
        LogArgs,
        LogPolicy,
    },
};

use crate::{
    chat::{
        ChatModelFamily,
        choose_checkpoint,
    },
    support::ModelFitArgs,
};

/// Fetches checkpoints into the weights cache.
///
/// Each name chooses as `--model` does, held to the device a run would load
/// it on: a name of several builds the one that fits, a build too large for
/// it refused (`--ignore-fit` fetches it anyway).
#[derive(clap::Args, Debug)]
pub struct ChatFetchCommand {
    #[clap(flatten)]
    logging: LogArgs,

    #[clap(flatten)]
    cache: WeightsCacheArgs,

    #[clap(flatten)]
    fit: ModelFitArgs,

    /// Checkpoints, each as `--model` takes one (`list` shows the names).
    #[arg(required = true)]
    names: Vec<String>,
}

impl ChatFetchCommand {
    /// Fetches each name: `family`'s, or outside `family` its own family's.
    pub fn run(
        &self,
        family: Option<ChatModelFamily>,
    ) -> BunsenResult<()> {
        self.logging
            .init(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))?;
        let cache = self.cache.init()?;
        let fit = self.fit.fit()?;
        for name in &self.names {
            let (family, name) =
                choose_checkpoint(family, std::slice::from_ref(name), &Default::default(), fit)?;
            family.fetch(&name, &cache)?;
        }
        Ok(())
    }
}
