//! # The depth estimation kits' pretrained pathways, as one table
//!
//! Every depth estimation kit's factory is a
//! [`DensePredictorKitFactory`](crate::kits::images::support::pretrained::DensePredictorKitFactory),
//! type-erased: [`depth_kit_factories`] lists them, and
//! [`dense_kit_for`](crate::kits::images::support::pretrained::dense_kit_for)
//! picks the one a checkpoint name loads through. A new kit is one entry in
//! the table.
//!
//! The table needs the `store` feature.

#[cfg(feature = "store")]
mod kit_table;

#[cfg(feature = "store")]
pub use kit_table::*;
