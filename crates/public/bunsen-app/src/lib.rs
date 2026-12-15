//! Shared command-line plumbing for bunsen's example binaries.
//!
//! - [`cache`]: the weights cache's flags, and its `path`, `list` and `clear`
//!   commands.
//! - [`catalog`]: the build catalogs' commands: import catalogs, then dump,
//!   browse, show, resolve and select over them.
//! - [`choose`]: how a command chooses its model: `--model`, the selection
//!   flags, `--patch` and `--ignore-fit`, over a core model menu.
//! - [`device`]: `--device` and `--device-index`, resolved into a configured
//!   burn `Device` (its default float f32).
//! - [`did_you_mean`]: a failed lookup's nearest names, as an error's help.
//! - [`error_exit`]: how a binary ends on an error: the brief report, or the
//!   full one for a bug or under `-v`, and the error's exit code.
//! - [`format`](mod@format): `--format`, YAML or JSON.
//! - [`logging`]: log-level flags.
//! - [`placement`]: `--cpus`, the CPUs the process's threads run on; an
//!   accelerated device's threads pinned under one L3 cache by default.
//! - [`precision`]: `--min-precision`, a floor under a loaded model's dtypes,
//!   and `--init-dtype`, the dtype a program creates its own tensors in.
//! - [`run`]: a model run's flags (logging, cache, device, load floor) as one
//!   group, and the run they open.
//! - [`shards`]: dataset shard selection and fetch policy.
//!
//! An example's backend features forward here (`wgpu = ["bunsen-app/wgpu"]`),
//! as does `tui` for the training examples.
//!
//! ## Crate Features
#![doc = document_features::document_features!()]

pub mod cache;
pub mod catalog;
pub mod choose;
pub mod device;
pub mod did_you_mean;
pub mod error_exit;
pub mod format;
pub mod logging;
pub mod placement;
pub mod precision;
pub mod run;
pub mod shards;
