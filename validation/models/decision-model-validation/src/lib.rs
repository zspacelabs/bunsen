//! # Typed decision model validation
//!
//! bunsen's `kits::language::decision` kits held to independent references,
//! against its upstream encoder and decision head: by the group of the model
//! each kit builds, then by family (the kit):
//!
//! - [`laya`] (`laya`).
//!
//! A test's path is its group, its family, then its check and row
//! (`laya::laya::upstream::laya`); `cargo validate run --select
//! decision::laya::laya` runs one family's tests (`validation/README.md`).

pub mod laya;
