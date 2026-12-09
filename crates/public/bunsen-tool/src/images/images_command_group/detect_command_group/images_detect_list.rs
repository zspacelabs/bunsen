//! `images detect list`.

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
        DEFAULT_DETECTOR,
        detector_factory,
        detector_rows,
    },
    support::{
        print_model_row,
        print_providers,
    },
};

/// Lists the checkpoints.
#[derive(clap::Args, Debug)]
pub struct ImagesDetectListCommand {
    #[clap(flatten)]
    logging: LogArgs,

    #[clap(flatten)]
    cache: WeightsCacheArgs,

    /// Also print each file's first source, where it is fetched from (as
    /// `url: ...`).
    #[arg(long)]
    urls: bool,
}

impl ImagesDetectListCommand {
    /// Prints the checkpoints.
    pub fn run(&self) -> BunsenResult<()> {
        self.logging
            .init(LogPolicy::new(LevelFilter::Info, LevelFilter::Info))?;
        let cache = self.cache.init()?;
        println!("cache: {}", cache.cache_dir().display());
        println!();
        println!("# detection checkpoints (the default: {DEFAULT_DETECTOR})");
        println!();
        print_providers(detector_factory()?.providers());
        for (id, row) in &detector_rows()? {
            print_model_row(&cache, id, row, DEFAULT_DETECTOR, self.urls);
        }
        Ok(())
    }
}
