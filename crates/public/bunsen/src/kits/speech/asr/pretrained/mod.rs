//! # The speech recognition kits' pretrained pathways, as one table
//!
//! Every speech recognition kit's factory is a
//! [`KitFactory`](crate::data::builds::KitFactory), type-erased:
//! [`asr_kit_factories`] lists them, for a tool that lists and fetches any
//! kit's checkpoints; a new kit is one entry in it. Loading stays each kit's
//! own: its model plugs into the area's driver its own way.
//!
//! The table needs the `store` feature.

#[cfg(feature = "store")]
mod kit_table;

#[cfg(feature = "store")]
pub use kit_table::*;
