//! [`ListArgs`] and [`ListSection`]: a `list` command's flags and sections.

use std::sync::Arc;

use bunsen::{
    data::{
        builds::BuildProvider,
        catalog::ResolvedBuild,
    },
    errors::BunsenResult,
};
use bunsen_app::{
    cache::WeightsCacheArgs,
    logging::{
        LevelFilter,
        LogArgs,
        LogPolicy,
    },
};

use crate::support::{
    print_model_row,
    print_providers,
};

/// A `list` command's flags, for `#[command(flatten)]`: logging, the
/// weights cache, and `--urls`.
#[derive(clap::Args, Debug)]
pub struct ListArgs {
    /// The log levels.
    #[clap(flatten)]
    pub logging: LogArgs,

    /// The weights cache.
    #[clap(flatten)]
    pub cache: WeightsCacheArgs,

    /// Also print each file's first source, where it is fetched from (as
    /// `url: ...`).
    #[arg(long)]
    pub urls: bool,
}

/// One section of a listing: a kit's or a family's checkpoints.
pub struct ListSection {
    /// What the checkpoints are: `qwen3`, `detection`.
    pub title: String,

    /// The name its commands load when none is given.
    pub default: String,

    /// Its providers, in search order.
    pub providers: Vec<Arc<dyn BuildProvider>>,

    /// Its listed builds, each by its id (`provider:ref`).
    pub rows: Vec<(String, ResolvedBuild)>,
}

impl ListArgs {
    /// Prints the cache's directory, then each of `sections`: its title and
    /// default, its providers ([`print_providers`]), and each row
    /// ([`print_model_row`]).
    ///
    /// # Errors
    /// As [`LogArgs::try_init`], [`WeightsCacheArgs::try_init`] and `sections`.
    pub fn run(
        &self,
        sections: impl FnOnce() -> BunsenResult<Vec<ListSection>>,
    ) -> BunsenResult<()> {
        self.logging
            .try_init(LogPolicy::new(LevelFilter::Info, LevelFilter::Info))?;
        let cache = self.cache.try_init()?;
        println!("cache: {}", cache.cache_dir().display());
        for section in sections()? {
            println!();
            println!(
                "# {} checkpoints (the default: {})",
                section.title, section.default
            );
            print_providers(&section.providers);
            for (id, row) in &section.rows {
                print_model_row(&cache, id, row, &section.default, self.urls);
            }
        }
        Ok(())
    }
}
