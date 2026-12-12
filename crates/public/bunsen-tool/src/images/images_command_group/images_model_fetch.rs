//! `images <task> fetch`.

use bunsen::errors::BunsenResult;

use crate::{
    images::ImageTask,
    support::FetchArgs,
};

/// Fetches an image task's checkpoints into the weights cache.
#[derive(clap::Args, Debug)]
pub struct ImagesModelFetchCommand {
    #[clap(flatten)]
    fetch: FetchArgs,

    /// Checkpoint names, as `--model` takes them (`list` shows them).
    #[arg(required = true)]
    names: Vec<String>,
}

impl ImagesModelFetchCommand {
    /// Fetches the checkpoints of `task`.
    pub fn run(
        &self,
        task: ImageTask,
    ) -> BunsenResult<()> {
        self.fetch
            .run(&self.names, |name, fit, cache| task.fetch(name, fit, cache))
    }
}
