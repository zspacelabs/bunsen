//! # Pretrained `VoxCPM` models
//!
//! The kit has one loader per upstream layout, each with its own catalog
//! contract and default; every loader tags its rows with the kit's name,
//! [`VOXCPM_KIT`].
//!
//! ## Caramel
//!
//! [`default_caramel_factory`] is the index of Caramel-2's release layout,
//! the built-in catalog's builds of [`CARAMEL_CATALOG_CONTRACT`]: one row,
//! `catalog:cloudy/caramel/caramel-2`, Cloudy's release
//! (`naklecha/caramel-2`, Apache-2.0 weights), every file pinned to its
//! digest at a fixed revision: `model.safetensors` (the acoustic model in
//! bf16; 2.2 GB), `vocoder.safetensors` (f32; 183 MB), `voices.safetensors`
//! (the two stock voices), `config.json` (Caramel's own schema) and
//! `tokenizer.json`.
//!
//! [`CaramelConstructConfig`] reads them into a
//! [`VoxCpmConstruct`](super::VoxCpmConstruct). The geometry is
//! `config.json`'s, and the vocoder's width its file's.
//!
//! The whole module needs the `store` and `cache` features, both default.

mod construct;
mod providers;

pub use construct::*;
pub use providers::*;
