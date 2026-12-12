//! # The language model kits' pretrained pathways, as one table
//!
//! Every text generation kit's factory is an [`LmKitFactory`], type-erased:
//! [`lm_kit_factories`] lists them, each with its default checkpoint and the
//! `transformers` architectures it builds, and loads a checkpoint as a
//! [`DynCachedLm`](super::driver::DynCachedLm), whatever its model. A tool
//! that chats or continues text with any kit's model drives from that table,
//! so a new kit is one entry in it.
//!
//! The table needs the `store` feature.

#[cfg(feature = "store")]
mod kit_table;

#[cfg(feature = "store")]
pub use kit_table::*;
