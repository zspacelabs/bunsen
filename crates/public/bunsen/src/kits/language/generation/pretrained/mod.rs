//! # The language model kits' pretrained pathways, as one table
//!
//! Every text generation kit's factory is an [`LmKitFactory`], type-erased:
//! [`lm_kit_factories`] lists them, each with its default checkpoint and the
//! `transformers` architectures it builds, and loads a checkpoint as a
//! [`DynCachedLm`](super::driver::DynCachedLm), whatever its model. A tool
//! that chats or continues text with any kit's model drives from that table,
//! so a new kit is one entry in it.
//!
//! A tool names checkpoints by language model family, not by kit:
//! [`lm_families`] lists the families ([`LmFamilySpec`]), each a set of the
//! catalog's family groups with its chat and text-continuation defaults, and
//! [`lm_family_of`] finds a row's.
//!
//! The tables need the `store` feature.

#[cfg(feature = "store")]
mod families;
#[cfg(feature = "store")]
mod kit_table;

#[cfg(feature = "store")]
pub use families::*;
#[cfg(feature = "store")]
pub use kit_table::*;
