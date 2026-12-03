//! `decide fetch`.

use bunsen::{
    errors::BunsenResult,
    kits::language::decision::laya::pretrained::default_laya_factory,
};
use bunsen_app::{
    cache::WeightsCacheArgs,
    logging::{
        LogArgs,
        LogPolicy,
    },
};
use log::LevelFilter;

use crate::{
    decide::choose_decide_model,
    support::ModelFitArgs,
};

/// Fetches checkpoints into the weights cache.
///
/// Each name chooses as `decide run --model` does, held to the device a run
/// would load it on: a name of several builds the one that fits, a build too
/// large for it refused (`--ignore-fit` fetches it anyway).
#[derive(clap::Args, Debug)]
pub struct DecideFetchCommand {
    #[clap(flatten)]
    logging: LogArgs,

    #[clap(flatten)]
    cache: WeightsCacheArgs,

    #[clap(flatten)]
    fit: ModelFitArgs,

    /// Checkpoint names, as `--model` takes them (`list` shows them).
    #[arg(required = true)]
    names: Vec<String>,
}

impl DecideFetchCommand {
    pub fn run(&self) -> BunsenResult<()> {
        self.logging
            .init(LogPolicy::new(LevelFilter::Info, LevelFilter::Info))?;
        let cache = self.cache.init()?;
        let factory = default_laya_factory()?;
        let fit = self.fit.fit()?;
        for name in &self.names {
            let name = choose_decide_model(std::slice::from_ref(name), &Default::default(), fit)?;
            let model = factory.resolve(&name, &cache)?;
            let map = model.plan(&cache)?;
            let loaded = cache.load(&map)?;
            println!("{}:", model.id());
            for (key, part) in loaded.iter() {
                println!("  {key}: {}", part.path.display());
            }
        }
        Ok(())
    }
}
