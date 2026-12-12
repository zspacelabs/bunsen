//! The build catalogs' commands: dump, browse, show, resolve and select over
//! a base catalog and the extensions the command line adds
//! ([`bunsen::data::catalog`]), and those extensions' flags
//! ([`CatalogExtArgs`]).
//!
//! ```text
//! catalog tree
//! catalog dump --format json
//! catalog --catalog-ext-path local.yml show qwen3
//! catalog resolve large-v3 --preset translate
//! catalog select qwen3 --off thinking --select '{limit: 1}'
//! catalog select whisper --select '{weigh: {by: [{release: latest}]}}' --rank
//! catalog select --select-help
//! catalog releases release
//! ```
//!
//! The catalog is the embedding binary's, which it hands
//! [`run`](CatalogCommand::run) with its extensions imported over it
//! ([`CatalogExtArgs`], flattened at the binary's top level): bunsen-tool's is
//! the process catalog
//! ([`process_stack`](bunsen::data::catalog::process_stack)), the built-in
//! one with the extensions installed, so `catalog` shows what a run loads.
//!
//! `select` stands in for a tool that chooses builds: it turns its preset
//! flags into the presets it applies and a prefix that keeps only the builds
//! they apply to
//! ([`prefix_stage`](bunsen::data::catalog::presets::PresetSelection::prefix_stage)),
//! its `--select` expressions and `--unset`s into stages, and composes them
//! over its defaults
//! ([`SelectionContext::compose`](bunsen::data::catalog::select::choose::SelectionContext::compose)).
//! A tool takes the same flags by flattening [`SelectionStageArgs`].

#[macro_use]
mod support;

mod catalog_ext_args;
mod command;
mod inspect;
mod preset_args;
mod resolve;
mod select;
mod tree;

pub use bunsen::data::catalog::select::{
    menu::SelectionFlags,
    query::stage_line,
};
pub use catalog_ext_args::CatalogExtArgs;
pub use command::{
    CatalogAction,
    CatalogCommand,
};
pub use preset_args::PresetArgs;
pub use select::{
    SelectArgs,
    SelectionStageArgs,
    parse_stages,
    select_help,
};
pub use tree::{
    AliasView,
    DumpFormat,
    axes_text,
};
#[cfg(test)]
mod tests;
