//! [`ListArgs`] and [`ListSection`]: a `list` command's flags and sections.

use std::sync::Arc;

use bunsen::{
    data::{
        builds::{
            BuildProvider,
            KitFactory,
        },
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

impl ListSection {
    /// `kit`'s section, titled `title`: its providers and rows, `default` the
    /// name its commands load when none is given.
    ///
    /// # Errors
    /// As [`KitFactory::rows`].
    pub fn of(
        title: impl Into<String>,
        default: impl Into<String>,
        kit: &dyn KitFactory,
    ) -> BunsenResult<Self> {
        Ok(Self {
            title: title.into(),
            default: default.into(),
            providers: kit.providers(),
            rows: kit.rows()?,
        })
    }
}

impl ListArgs {
    /// Prints the cache's directory, then each of `sections`: its title and
    /// default, its providers ([`print_providers`]), each row
    /// ([`print_model_row`]), and each provider that lists nothing
    /// (`hf:org/repo`) by what it answers.
    ///
    /// # Errors
    /// As [`LogArgs::init`], [`WeightsCacheArgs::init`] and `sections`.
    pub fn run(
        &self,
        sections: impl FnOnce() -> BunsenResult<Vec<ListSection>>,
    ) -> BunsenResult<()> {
        self.logging
            .init(LogPolicy::new(LevelFilter::Info, LevelFilter::Info))?;
        let cache = self.cache.init()?;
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
            for provider in &section.providers {
                if provider.list().is_empty() {
                    println!();
                    println!("{}:org/repo  {}", provider.name(), provider.description());
                }
            }
        }
        Ok(())
    }
}
