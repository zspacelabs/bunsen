//! The `doc-links` check: the Bunsen Modelopedia's bibliography and concept
//! registry, and the places that refer to them.
//!
//! Two TOML files in `book/modelopedia/` are the contract between the book's
//! Python build and the crates' docs:
//!
//! - `references.toml`, the bibliography ([`bibliography`]): one table per
//!   work, sorted by key, one key per URL, each cited somewhere;
//! - `concepts.toml`, the concept registry ([`registry`]): per concept, its
//!   page, its key citations, and the bunsen items that realise it. The only
//!   file that maps concepts to code.
//!
//! The check fails on a finding in either file, and on a registry module out
//! of date with the registry ([`registry_module`]): a `#[cfg(doc)]` module in
//! bunsen whose docs intra-doc-link every registry item, so `cargo doc` fails
//! on a rename that missed the registry. `--write` rewrites what is out of
//! date instead.

pub mod bibliography;
pub mod check;
pub mod registry;
pub mod registry_module;

pub use check::*;
