//! # Pretrained `VoxCPM` models
//!
//! The kit has one loader per upstream layout, each with its own catalog
//! contract and default; every loader tags its rows with the kit's name,
//! [`VOXCPM_KIT`].
//!
//! ## Caramel
//!
//! [`default_caramel_factory`] is the index of Caramel-2's release layout,
//! the built-in catalog's builds of [`CARAMEL_CATALOG_CONTRACT`], every file
//! pinned to its digest at a fixed revision: `model.safetensors` (the
//! acoustic model in bf16; 2.2 GB), `vocoder.safetensors` (f32; 183 MB),
//! `voices.safetensors` (the stock voices), `config.json` (Caramel's own
//! schema) and `tokenizer.json`. Its rows, the `*/caramel` families:
//!
//! - `cloudy/caramel/caramel-2`, the default: Cloudy's release
//!   (`naklecha/caramel-2`, Apache-2.0 weights), English, 2 voices;
//! - `pratos/caramel/caramel-2-hindi-marathi`, a community fine-tune
//!   (`pratos/caramel-2-hindi-marathi`, Apache-2.0): Hindi, Marathi and
//!   English, Caramel-2's 2 voices;
//! - `ekremcet/caramel/caramel-2-tr`, a community fine-tune
//!   (`ekremcet/caramel-2-tr`, Apache-2.0): Turkish, 4 voices of its own.
//!
//! The fine-tunes ship Caramel-2's `config.json`, `tokenizer.json` and
//! `vocoder.safetensors` byte for byte, each from its own repo.
//!
//! [`CaramelConstructConfig`] reads them into a
//! [`VoxCpmConstruct`](super::VoxCpmConstruct). The geometry is
//! `config.json`'s, the vocoder's width its file's, and the languages the
//! row's `language` tag ([`caramel_languages`]).
//!
//! The whole module needs the `store` and `cache` features, both default.

mod construct;
mod providers;

pub use construct::*;
pub use providers::*;
