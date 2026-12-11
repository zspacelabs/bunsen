//! `images depth fetch`.

use bunsen::errors::BunsenResult;

use crate::{
    images::fetch_depth_estimator,
    support::FetchArgs,
};

/// Fetches checkpoints into the weights cache.
#[derive(clap::Args, Debug)]
pub struct ImagesDepthFetchCommand {
    #[clap(flatten)]
    fetch: FetchArgs,

    /// Checkpoint names, as `--model` takes them (`list` shows them).
    #[arg(required = true)]
    names: Vec<String>,
}

impl ImagesDepthFetchCommand {
    /// Fetches the checkpoints.
    pub fn run(&self) -> BunsenResult<()> {
        self.fetch.run(&self.names, fetch_depth_estimator)
    }
}
