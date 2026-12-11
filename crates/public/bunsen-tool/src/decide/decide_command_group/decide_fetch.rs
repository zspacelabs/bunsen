//! `language decide fetch`.

use bunsen::{
    errors::BunsenResult,
    kits::language::decision::laya::pretrained::default_laya_factory,
};

use crate::{
    decide::choose_decide_model,
    support::FetchArgs,
};

/// Fetches checkpoints into the weights cache.
///
/// Each name chooses as `language decide run --model` does, held to the device
/// a run would load it on: a name of several builds the one that fits, a build
/// too large for it refused (`--ignore-fit` fetches it anyway).
#[derive(clap::Args, Debug)]
pub struct DecideFetchCommand {
    #[clap(flatten)]
    fetch: FetchArgs,

    /// Checkpoint names, as `--model` takes them (`list` shows them).
    #[arg(required = true)]
    names: Vec<String>,
}

impl DecideFetchCommand {
    pub fn run(&self) -> BunsenResult<()> {
        let factory = default_laya_factory()?;
        self.fetch.run(&self.names, |name, fit, cache| {
            let name = choose_decide_model(&[name.to_string()], &Default::default(), fit)?;
            factory.fetch(&name, cache)
        })
    }
}
