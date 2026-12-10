//! `images segment list`.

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
        DEFAULT_SEGMENTER,
        segmenter_factory,
        segmenter_rows,
    },
    support::{
        print_model_row,
        print_providers,
    },
};

/// Lists the checkpoints.
#[derive(clap::Args, Debug)]
pub struct ImagesSegmentListCommand {
    #[clap(flatten)]
    logging: LogArgs,

    #[clap(flatten)]
    cache: WeightsCacheArgs,

    /// Also print each file's first source, where it is fetched from (as
    /// `url: ...`).
    #[arg(long)]
    urls: bool,
}

impl ImagesSegmentListCommand {
    /// Prints the checkpoints.
    pub fn run(&self) -> BunsenResult<()> {
        self.logging
            .init(LogPolicy::new(LevelFilter::Info, LevelFilter::Info))?;
        let cache = self.cache.init()?;
        println!("cache: {}", cache.cache_dir().display());
        println!();
        println!("# semantic segmentation checkpoints (the default: {DEFAULT_SEGMENTER})");
        println!();
        print_providers(segmenter_factory()?.providers());
        for (id, row) in &segmenter_rows()? {
            print_model_row(&cache, id, row, DEFAULT_SEGMENTER, self.urls);
        }
        Ok(())
    }
}
