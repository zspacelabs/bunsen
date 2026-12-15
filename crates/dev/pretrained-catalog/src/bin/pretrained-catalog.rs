//! `pretrained-catalog`: `bunsen-tool catalog`'s commands
//! ([`bunsen_app::catalog`]) over the example catalogs
//! (`catalog::testing::fixtures`) rather than the built-in one, without the
//! model kits bunsen-tool builds.
//!
//! ```text
//! pretrained-catalog tree
//! pretrained-catalog --catalog-ext-path local.yml select qwen3 --off thinking --select '{limit: 1}'
//! ```

use std::process::ExitCode;

use bunsen_app::{
    catalog::{
        CatalogCommand,
        CatalogExtArgs,
    },
    error_exit::{
        ErrorExit,
        ReportArgs,
    },
};
use clap::Parser;

/// The example build catalogs: browse them, resolve builds, select them.
///
/// The example catalogs (prelude, commons, qwen3, whisper), with any
/// `--catalog-ext-path` and `--catalog-ext-yaml` extensions imported over
/// them in order.
///
/// A failure prints the brief report, or the full one for a bug or under
/// `-v`, and exits with the error's code, as `bunsen-tool` does.
#[derive(Parser, Debug)]
#[command(name = "pretrained-catalog", version)]
struct Cli {
    #[command(flatten)]
    ext: CatalogExtArgs,

    #[command(flatten)]
    report: ReportArgs,

    #[command(flatten)]
    command: CatalogCommand,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let verbose = cli.report.verbose > 0;
    match bunsen::data::catalog::testing::fixtures::example_stack()
        .and_then(|base| cli.ext.extend(base))
        .and_then(|base| cli.command.run(base))
    {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => ErrorExit::new(error, verbose).print(),
    }
}
