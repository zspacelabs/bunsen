//! `images depth list`.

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
    images::{
        DEFAULT_DEPTH_ESTIMATOR,
        depth_estimator_factory,
        depth_estimator_rows,
    },
    support::{
        print_model_row,
        print_providers,
    },
};

/// Lists the checkpoints.
#[derive(clap::Args, Debug)]
pub struct ImagesDepthListCommand {
    #[clap(flatten)]
    logging: LogArgs,

    #[clap(flatten)]
    cache: WeightsCacheArgs,

    /// Also print each file's first source, where it is fetched from (as
    /// `url: ...`).
    #[arg(long)]
    urls: bool,
}

impl ImagesDepthListCommand {
    /// Prints the checkpoints.
    pub fn run(&self) -> BunsenResult<()> {
        self.logging
            .init(LogPolicy::new(LevelFilter::Info, LevelFilter::Info))?;
        let cache = self.cache.init()?;
        println!("cache: {}", cache.cache_dir().display());
        println!();
        println!("# depth estimation checkpoints (the default: {DEFAULT_DEPTH_ESTIMATOR})");
        println!();
        print_providers(depth_estimator_factory()?.providers());
        for (id, row) in &depth_estimator_rows()? {
            print_model_row(&cache, id, row, DEFAULT_DEPTH_ESTIMATOR, self.urls);
        }
        Ok(())
    }
}
