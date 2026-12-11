//! `asr family <family> fetch` and `asr diarize fetch`.

use bunsen::errors::BunsenResult;

use crate::{
    asr::AsrKit,
    support::FetchArgs,
};

/// Brings every file of the named models into the weights cache, fetching
/// what is not local, and prints where each one is: a deployment that
/// runs offline fills its cache this way ahead of time.
#[derive(clap::Args, Debug)]
pub struct AsrKitFetchCommand {
    #[clap(flatten)]
    fetch: FetchArgs,

    /// Model names, as `--model` takes them (`list` shows them).
    #[arg(required = true)]
    pub names: Vec<String>,
}

impl AsrKitFetchCommand {
    pub fn run(
        &self,
        kit: AsrKit,
    ) -> BunsenResult<()> {
        self.fetch
            .run(&self.names, |name, fit, cache| kit.fetch(name, fit, cache))
    }
}
