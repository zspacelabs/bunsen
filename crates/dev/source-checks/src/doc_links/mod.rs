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
//! A concept's text lives in architecture fragments ([`fragments`]),
//! `crates/public/bunsen/doc/architecture/<concept>/<section>.md`, which
//! bunsen's docs include, `#[doc = architecture_doc!("<concept>/<section>")]`,
//! and the book renders. An include is part of the doc comment around it: the
//! labels its fragment uses are defined at that doc comment's end. Which items
//! include which fragments follows the registry ([`items`]): the concept's
//! home item (its first) includes every fragment, and its other items the
//! summary alone, with a link to the page. A book page includes a fragment by
//! `{{frag:<concept>/<section>}}`; `--render <dir>` writes each fragment's
//! HTML for it ([`render`]), which the book's build takes in.
//!
//! Each registry item has a page in the API docs ([`item_pages`]): its
//! kind, and where rustdoc documents it, found with `syn`. `--render` writes
//! each one's URL to `<dir>/items.json` too, for the "In bunsen" box that
//! ends every concept's page.
//!
//! A fragment shows a figure, `![..][fig:<name>]`, from the tree's
//! `fig/<name>.svg`, which the book's generators write: the doc comment that
//! includes the fragment embeds it by an `embed_doc_image::embed_image!`
//! attribute, this tool's to write like the other definitions, and the book
//! inlines it.
//!
//! The check fails on a finding in either file; on a label that names no
//! concept, section (an anchor on the page, or a fragment), work or figure
//! file; on a fragment out of place, whose concept the registry lacks, or
//! that nothing (no doc comment, no page) includes; on an include of a
//! fragment that isn't there, in a doc comment or a page, or one the
//! registry's items don't call for; on a figure out of place: a file in
//! `fig/` that no fragment shows or that isn't `<name>.svg`, a figure in a
//! summary or in a doc comment's own lines, or one embedded by two doc
//! comments; on a registry item that has no page; and on what is out of
//! date with them: a doc comment's definitions, or the registry module
//! ([`registry_module`]), a `#[cfg(doc)]` module in bunsen whose docs
//! intra-doc-link every registry item, so `cargo doc` fails on a rename that
//! missed the registry. `--write` rewrites what is out of date instead.

pub mod bibliography;
pub mod check;
pub mod doc_comments;
pub mod fragments;
pub mod item_pages;
pub mod items;
pub mod registry;
pub mod registry_module;
pub mod render;

pub use check::*;
