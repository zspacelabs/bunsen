//! [`FetchArgs`]: a `fetch` command's flags, and what it prints.

use std::io::Write;

use bunsen::{
    data::{
        builds::{
            BuildFactory,
            ConstructInit,
        },
        cache::verify_sha256,
        catalog::ResolvedBuild,
        resources::{
            LoadedResourceSet,
            ResourceCache,
        },
    },
    errors::{
        BunsenResult,
        sys_at,
    },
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
    ModelFit,
    ModelFitArgs,
};

/// A `fetch` command's flags, for `#[command(flatten)]`: logging, the
/// weights cache, the device the fetch is held to, and `--verify`. The
/// command declares its names.
///
/// A fetch brings every file of each name into the cache and prints where
/// each one is: a deployment that runs offline fills its cache this way
/// ahead of time. Each name chooses as a run's `--model` does, held to the
/// device a run would load it on: a name of several builds the one that
/// fits, a build too large for it refused (`--ignore-fit` fetches it
/// anyway).
#[derive(clap::Args, Debug)]
pub struct FetchArgs {
    /// The log levels.
    #[clap(flatten)]
    pub logging: LogArgs,

    /// The weights cache.
    #[clap(flatten)]
    pub cache: WeightsCacheArgs,

    /// The device the fetch is held to.
    #[clap(flatten)]
    pub fit: ModelFitArgs,

    /// Re-hash each pinned file once it is local, the cached ones included.
    #[arg(long)]
    pub verify: bool,
}

impl FetchArgs {
    /// Starts logging, and opens the cache and the fit (the device, read
    /// for its memory).
    ///
    /// # Errors
    /// As [`LogArgs::init`], [`WeightsCacheArgs::init`] and
    /// [`ModelFitArgs::fit`].
    pub fn open(&self) -> BunsenResult<(ResourceCache, Option<ModelFit>)> {
        self.logging
            .init(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))?;
        Ok((self.cache.init()?, self.fit.fit()?))
    }

    /// Fetches each of `names` through `fetch` (a name, the fit, the cache:
    /// the build's id and what the cache holds for it), and prints each
    /// ([`print_fetched`], verifying with `--verify`).
    ///
    /// # Errors
    /// As [`open`](Self::open), `fetch` and [`print_fetched`].
    pub fn run(
        &self,
        names: &[String],
        fetch: impl Fn(
            &str,
            Option<ModelFit>,
            &ResourceCache,
        ) -> BunsenResult<(String, LoadedResourceSet)>,
    ) -> BunsenResult<()> {
        let (cache, fit) = self.open()?;
        let mut out = std::io::stdout().lock();
        for name in names {
            let (id, loaded) = fetch(name, fit, &cache)?;
            print_fetched(&mut out, &id, &loaded, self.verify)?;
        }
        Ok(())
    }
}

/// Prints a fetched build: `{id}:`, then each file as `  {key}: {path}
/// ({provenance})`; with `verify`, each pinned file re-hashed against its
/// pin.
///
/// # Errors
/// [`DigestMismatch`](bunsen::errors::DigestMismatch) for a verified file
/// that does not hash to its pin; a write's failure.
pub fn print_fetched(
    out: &mut impl Write,
    id: &str,
    loaded: &LoadedResourceSet,
    verify: bool,
) -> BunsenResult<()> {
    let w = |e| sys_at("write to", "stdout")(e);
    writeln!(out, "{id}:").map_err(w)?;
    for (key, part) in loaded.iter() {
        writeln!(
            out,
            "  {key}: {} ({})",
            part.path.display(),
            part.provenance
        )
        .map_err(w)?;
        if verify {
            match loaded.map.get(key).and_then(|r| r.sha256.as_deref()) {
                Some(sha256) => {
                    verify_sha256(&part.path, sha256)?;
                    writeln!(out, "    sha256 {sha256} ok").map_err(w)?;
                }
                None => writeln!(out, "    (unpinned; no digest to verify against)").map_err(w)?,
            }
        }
    }
    Ok(())
}

/// Refuses the build `lookup` found when it does not fit
/// ([`ModelFit::check`]): how a fetch that chooses from no menu holds a
/// named build to the device. A name no lookup answers (a ref,
/// `hf:org/repo`, whose size is known only once it is resolved) is left to
/// the fetch.
///
/// # Errors
/// As [`ModelFit::check`].
pub fn check_fit(
    fit: Option<ModelFit>,
    lookup: BunsenResult<(String, ResolvedBuild)>,
) -> BunsenResult<()> {
    match (fit, lookup) {
        (Some(fit), Ok((_, build))) => fit.check(&build),
        _ => Ok(()),
    }
}

/// `factory`'s fetch of `name`, held to `fit` ([`check_fit`]).
///
/// # Errors
/// As [`check_fit`] and [`BuildFactory::fetch`].
pub fn fetch_fitting<H: ConstructInit>(
    factory: &BuildFactory<H>,
    name: &str,
    fit: Option<ModelFit>,
    cache: &ResourceCache,
) -> BunsenResult<(String, LoadedResourceSet)> {
    check_fit(fit, factory.lookup(name))?;
    factory.fetch(name, cache)
}
