//! # `cargo catalog`: builds bunsen's built-in catalog
//!
//! ```text
//! cargo catalog build  [--kit K]... [--verify-remote]
//! cargo catalog check  [--kit K]... [--verify-remote]
//! cargo catalog update [--kit K]... [--verify-remote]
//! cargo catalog timm-rows [--kit K]... [--refresh]
//! cargo catalog revisions [--kit K]... [--refresh]
//! ```
//!
//! The sources are the probe contracts in `probe_contracts/`: a
//! `MANIFEST.txt` listing the layers in import order, with the bunsen
//! feature each needs, and one keyed catalog layer per line, the prelude
//! first. A source writes what a person decides: the namespaces, builds,
//! template classes, presets and resources. The builder adds what is read
//! ([`catalog_build`](bunsen::kits::support::pretrained::catalog_build)):
//! every kit's contract, into the prelude's `$contracts`
//! ([`catalog_contracts`](bunsen::kits::support::pretrained::catalog_contracts)); each
//! file's digest and size, from the Hub's listing or the file; a
//! checkpoint's dtype, from its `config.json`; and the presets the probes
//! find, from the files they read. Every built layer imports into one stack,
//! or the build fails.
//!
//! - `build` writes the catalog into the validation workspace's
//!   `target/catalog-builder/catalog/`.
//! - `check` builds, then fails when the checked-in catalog,
//!   `crates/public/bunsen-catalog/catalog/`, differs: a change to a source, to
//!   the kits' contracts or probes, to the builder, or to a remote.
//! - `update` builds, then replaces the checked-in catalog with the build.
//!
//! Each layer's build is kept in `target/catalog-builder/layers/`, keyed by
//! its source, the builder's version and, for the prelude, the contracts:
//! a layer whose key is there is not built again, so `check` and `update`
//! need the network only for what changed. `--kit K` builds the layer `K`
//! from the remotes again, whatever the cache holds; `--verify-remote`
//! fetches every file built and checks it hashes to its pin.
//!
//! `timm-rows` writes a kit's timm hub builds into its source, from the
//! Hub ([`timm_rows`]): the repos of its architectures' names that it can load,
//! each pinned to a revision. `cargo catalog update --kit K` then builds them.
//!
//! `revisions` writes each build's revision table into its source, from the
//! Hub's branches its `$branches` glob matches ([`revisions`]): a checkpoint
//! suite's training checkpoints, each pinned to its commit.
//!
//! Nothing else in the validation workspace uses this crate: the kits and
//! their checks read the built catalog, through bunsen.

use std::process::ExitCode;

use bunsen::kits::support::pretrained::catalog_build::{
    CatalogRemote,
    HttpRemote,
};
use clap::{
    Args,
    Parser,
    Subcommand,
};

pub mod catalog;
pub mod revisions;
pub mod timm_rows;

/// Builds bunsen's built-in catalog from its probe contracts.
#[derive(Debug, Parser)]
#[command(name = "cargo catalog")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Build the catalog into `target/catalog-builder/catalog/`.
    Build(BuildArgs),

    /// Build, then fail if the checked-in catalog differs.
    Check(BuildArgs),

    /// Build, then replace the checked-in catalog.
    Update(BuildArgs),

    /// Write a kit's timm hub builds into its source, from the Hub.
    ///
    /// The repos of the kit's architecture names it can load, each pinned to
    /// its revision and card license; a row the source has keeps its pins.
    TimmRows(TimmRowsArgs),

    /// Write the builds' revision tables into their sources, from the Hub.
    ///
    /// Each table whose `$revisions` names `$branches`: the repo's branches
    /// the glob matches, each pinned to its commit; a revision the table has
    /// keeps its commit.
    Revisions(RevisionsArgs),
}

#[derive(Debug, Args)]
struct RevisionsArgs {
    /// Write this layer's tables; every layer's when none is named.
    #[arg(long = "kit", value_name = "K")]
    kits: Vec<String>,

    /// Pin every revision to its branch's commit now, not only the new ones.
    #[arg(long)]
    refresh: bool,
}

#[derive(Debug, Args)]
struct TimmRowsArgs {
    /// Write this kit's rows; every kit with timm rows when none is named.
    #[arg(long = "kit", value_name = "K")]
    kits: Vec<String>,

    /// Pin every row to the repo's revision now, not only the new ones.
    #[arg(long)]
    refresh: bool,
}

#[derive(Debug, Args)]
struct BuildArgs {
    /// Build this layer from the remotes again, whatever the cache holds.
    #[arg(long = "kit", value_name = "K")]
    kits: Vec<String>,

    /// Fetch every file built, and check it hashes to its pin.
    #[arg(long)]
    verify_remote: bool,
}

impl BuildArgs {
    fn options(&self) -> catalog::BuildOptions {
        catalog::BuildOptions {
            fresh: self.kits.clone(),
            all: self.verify_remote && self.kits.is_empty(),
            verify_remote: self.verify_remote,
        }
    }
}

/// Writes the timm rows of the kits `args` names into their sources.
fn timm_rows(
    remote: &dyn CatalogRemote,
    paths: &catalog::Paths,
    args: &TimmRowsArgs,
) -> Result<bool, String> {
    let kits = timm_rows::timm_kits();
    for name in &args.kits {
        if !kits.iter().any(|k| k.name == name) {
            let names: Vec<_> = kits.iter().map(|k| k.name).collect();
            return Err(format!(
                "no kit `{name}` has timm rows; those that do are {}",
                names.join(", ")
            ));
        }
    }
    for kit in kits
        .iter()
        .filter(|k| args.kits.is_empty() || args.kits.iter().any(|n| n == k.name))
    {
        let path = paths.sources.join(kit.source_file());
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let generated = timm_rows::generate(remote, kit, &text, args.refresh)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        for skipped in &generated.skipped {
            eprintln!("  not a row: {}: {}", skipped.repo, skipped.reason);
        }
        std::fs::write(&path, &generated.text)
            .map_err(|e| format!("write {}: {e}", path.display()))?;
        eprintln!(
            "wrote {} timm rows into {}; `cargo catalog update --kit {}` builds them",
            generated.rows.len(),
            path.display(),
            kit.name
        );
    }
    Ok(true)
}

/// Writes the revision tables of the layers `args` names into their
/// sources.
fn revisions(
    remote: &dyn CatalogRemote,
    paths: &catalog::Paths,
    args: &RevisionsArgs,
) -> Result<bool, String> {
    let manifest_path = paths.sources.join(catalog::MANIFEST);
    let manifest = catalog::parse_manifest(
        &std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("read {}: {e}", manifest_path.display()))?,
    )
    .map_err(|e| format!("{}: {e}", manifest_path.display()))?;
    for name in &args.kits {
        if !manifest.iter().any(|e| e.name() == name) {
            let names: Vec<_> = manifest.iter().map(catalog::ManifestEntry::name).collect();
            return Err(format!(
                "no layer `{name}`; the layers are {}",
                names.join(", ")
            ));
        }
    }
    for entry in manifest
        .iter()
        .filter(|e| args.kits.is_empty() || args.kits.iter().any(|n| n == e.name()))
    {
        let path = paths.sources.join(&entry.file);
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let generated = revisions::generate(remote, &text, args.refresh)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if generated.tables.is_empty() {
            continue;
        }
        if generated.text != text {
            std::fs::write(&path, &generated.text)
                .map_err(|e| format!("write {}: {e}", path.display()))?;
        }
        for (build, count) in &generated.tables {
            eprintln!("{build}: {count} revisions");
        }
        eprintln!(
            "wrote {} revision tables into {}; `cargo catalog update --kit {}` builds them",
            generated.tables.len(),
            path.display(),
            entry.name()
        );
    }
    Ok(true)
}

fn run(cli: Cli) -> Result<bool, String> {
    let paths = catalog::Paths::of_checkout();
    let remote = HttpRemote;
    let (args, after) = match &cli.command {
        Command::Build(args) => (args, None),
        Command::Check(args) => (args, Some(false)),
        Command::Update(args) => (args, Some(true)),
        Command::TimmRows(args) => return timm_rows(&remote, &paths, args),
        Command::Revisions(args) => return revisions(&remote, &paths, args),
    };
    let built = catalog::build(&remote, &paths, &args.options())?;
    catalog::write_dir(&built, &paths.built())?;
    eprintln!("built: {}", paths.built().display());
    match after {
        None => Ok(true),
        Some(false) => {
            let differ = catalog::differences(&built, &paths.checked_in)?;
            if differ.is_empty() {
                eprintln!("{} is current", paths.checked_in.display());
                return Ok(true);
            }
            eprintln!("{} is out of date:", paths.checked_in.display());
            for line in differ {
                eprintln!("  {line}");
            }
            eprintln!("`cargo catalog update` replaces it with the build");
            Ok(false)
        }
        Some(true) => {
            catalog::write_dir(&built, &paths.checked_in)?;
            eprintln!("wrote {}", paths.checked_in.display());
            Ok(true)
        }
    }
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
