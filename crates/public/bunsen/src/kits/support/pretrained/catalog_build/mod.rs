//! # Building catalog layers from their sources
//!
//! A catalog layer's source names each build's Hub repo at a revision, and
//! the probes to run over its files; the layer is the source with those
//! keys expanded: every resource pinned (SHA-256 and size, from the repo's
//! listing or the file's bytes), each checkpoint's dtype read from its
//! `config.json`, and the probes' findings in each build's presets.
//!
//! - [`CatalogLayerBuilder`]: a source, built into its layer.
//! - [`CatalogRemote`]: what a build reads from the network, and
//!   [`HttpRemote`], the network itself; [`hub_listing`] reads a repo's files
//!   through one.
//! - [`HubProbe`]: a Hub repo's build, written as a source from its files and a
//!   contract, built and checked over a stack: what a tool's `probe` writes.
//! - `testing` (the `testing` feature): `FakeRemote`, fixed answers by URL.
//!
//! The catalog builder (`cargo catalog`) builds the built-in catalog's
//! layers this way.

mod catalog_layer_builder;
mod catalog_remote;
mod hub_probe;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use catalog_layer_builder::*;
pub use catalog_remote::*;
pub use hub_probe::*;
