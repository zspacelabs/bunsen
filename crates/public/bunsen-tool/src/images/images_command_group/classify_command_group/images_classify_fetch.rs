//! `images classify fetch`.

use bunsen::errors::BunsenResult;

use crate::{
    images::fetch_image_model,
    support::FetchArgs,
};

/// Fetches checkpoints into the weights cache.
#[derive(clap::Args, Debug)]
pub struct ImagesClassifyFetchCommand {
    #[clap(flatten)]
    fetch: FetchArgs,

    /// Checkpoint names, as `--model` takes them (`list` shows them).
    #[arg(required = true)]
    names: Vec<String>,
}

impl ImagesClassifyFetchCommand {
    /// Fetches the checkpoints.
    pub fn run(&self) -> BunsenResult<()> {
        self.fetch.run(&self.names, fetch_image_model)
    }
}
