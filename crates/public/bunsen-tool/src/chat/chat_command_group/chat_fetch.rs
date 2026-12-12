//! `chat fetch`.

use bunsen::errors::BunsenResult;

use crate::{
    chat::{
        LmFamily,
        choose_checkpoint,
    },
    support::FetchArgs,
};

/// Fetches checkpoints into the weights cache.
///
/// Each name chooses as `--model` does, held to the device a run would load
/// it on: a name of several builds the one that fits, a build too large for
/// it refused (`--ignore-fit` fetches it anyway).
#[derive(clap::Args, Debug)]
pub struct ChatFetchCommand {
    #[clap(flatten)]
    fetch: FetchArgs,

    /// Checkpoints, each as `--model` takes one (`list` shows the names).
    #[arg(required = true)]
    names: Vec<String>,
}

impl ChatFetchCommand {
    /// Fetches each name: `family`'s, or outside `family` its own family's.
    pub fn run(
        &self,
        family: Option<LmFamily>,
    ) -> BunsenResult<()> {
        self.fetch.run(&self.names, |name, fit, cache| {
            let (family, name) =
                choose_checkpoint(family, &[name.to_string()], &Default::default(), fit)?;
            LmFamily::or_of_ref(family, &name, cache)?.fetch(&name, cache)
        })
    }
}
