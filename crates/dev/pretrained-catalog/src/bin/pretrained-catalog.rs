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

use bunsen_app::catalog::{
    CatalogCommand,
    CatalogExtArgs,
};
use clap::Parser;

/// The example build catalogs: browse them, resolve builds, select them.
///
/// The example catalogs (prelude, commons, qwen3, whisper), with any
/// `--catalog-ext-path` and `--catalog-ext-yaml` extensions imported over
/// them in order.
#[derive(Parser, Debug)]
#[command(name = "pretrained-catalog", version)]
struct Cli {
    #[command(flatten)]
    ext: CatalogExtArgs,

    #[command(flatten)]
    command: CatalogCommand,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let base = match bunsen::data::catalog::testing::fixtures::example_stack()
        .and_then(|base| cli.ext.extend(base))
    {
        Ok(base) => base,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::FAILURE;
        }
    };
    match cli.command.run(base) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{}", error.message());
            ExitCode::FAILURE
        }
    }
}
