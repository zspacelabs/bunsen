//! `source-checks`: rules of the repository's source that the compiler can't
//! check.
//!
//! Run from the repository root; CI runs each check in its Clippy job.
//!
//! - `interop`: in `bunsen::kits`, external-format code (upstream mirrors,
//!   rekeys and loaders, `store`-gated code) lives in `interop` modules
//!   ([`interop`]).
//! - `doc-links`: the Bunsen Modelopedia's bibliography, concept registry and
//!   architecture fragments hold together, and the registry module is current
//!   ([`doc_links`]); `--render <dir>` also writes the fragments' HTML for the
//!   book, and the registry items' URLs in the API docs.

pub mod doc_links;
pub mod interop;

use std::process::ExitCode;

use clap::{
    Parser,
    Subcommand,
};

/// Checks the repository's source where the compiler can't.
#[derive(Debug, Parser)]
#[command(version)]
pub struct Cli {
    /// The check to run.
    #[command(subcommand)]
    pub command: Command,
}

/// A check.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// External-format code in `bunsen::kits` lives in `interop` modules.
    ///
    /// Fails on any finding.
    Interop(interop::InteropArgs),

    /// The modelopedia's bibliography, concept registry and architecture
    /// fragments hold together.
    ///
    /// Fails on any finding, or on a registry module out of date; `--write`
    /// rewrites that instead. `--render <DIR>` also writes the fragments'
    /// HTML for the book, and the registry items' URLs in the API docs.
    DocLinks(doc_links::DocLinksArgs),
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Interop(args) => interop::run(&args),
        Command::DocLinks(args) => doc_links::run(&args),
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(message) => {
            eprintln!("source-checks: {message}");
            ExitCode::from(2)
        }
    }
}
