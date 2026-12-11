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
//! The crates' docs cite them by link labels ([`doc_comments`]): a concept's
//! page as `[mp:<concept>]` (or a section of it, `[mp:<concept>/<section>]`),
//! a work as `[ref:<key>]`, each defined at the end of the doc comment that
//! uses it, by this tool alone.
//!
//! The check fails on a finding in either file; on a label that names no
//! concept, section anchor or work; and on what is out of date with them: a
//! doc comment's definitions, or the registry module ([`registry_module`]), a
//! `#[cfg(doc)]` module in bunsen whose docs intra-doc-link every registry
//! item, so `cargo doc` fails on a rename that missed the registry. `--write`
//! rewrites what is out of date instead.

pub mod bibliography;
pub mod check;
pub mod doc_comments;
pub mod registry;
pub mod registry_module;

pub use check::*;
