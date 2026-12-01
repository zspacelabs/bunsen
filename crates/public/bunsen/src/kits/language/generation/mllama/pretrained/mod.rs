//! # Pretrained Mllama models
//!
//! From a model's name to a loaded [`MllamaConstruct`], through the data
//! layer's pretrained machinery ([`data::pretrained`](crate::data::pretrained)).
//! The whole module needs the `store` and `cache` features.
//!
//! # The index
//!
//! [`default_mllama_factory`] is the index a caller holds, over two providers.
//! First the catalog rows, the built-in catalog's builds of
//! [`MLLAMA_CATALOG_CONTRACT`], whose geometries are
//! [`MllamaConfig`](crate::kits::language::generation::mllama::blocks::MllamaConfig)'s
//! prefabs'; each is a `transformers` checkpoint from Meta's `meta-llama/`
//! repos (gated: its license must be accepted on the Hugging Face Hub, by the
//! account whose token the fetch sends), its `config.json`, `tokenizer.json`,
//! `tokenizer_config.json`, `generation_config.json` and
//! `preprocessor_config.json`.
//!
//! - `meta/llama/llama-3.2-11b-vision-instruct`: the default, 21.3 GB, which in
//!   bf16 fits one 24 GB device only just; images in 560-pixel tiles.
//! - `meta/llama/llama-3.2-11b-vision`: its pretrained model, in 448-pixel
//!   tiles.
//!
//! Then `hf:org/repo` names any Hugging Face repo in `transformers`'
//! `MllamaForConditionalGeneration` layout.
//!
//! # Presets
//!
//! A construct carries the [`LmPolicy`](crate::kits::support::construct::LmPolicy)
//! its presets resolved to: its `generation_config.json`'s stop tokens and
//! sampling and, for the Instruct row, its `tokenizer_config.json`'s chat
//! template, which reads each message's content as typed parts (text and
//! images:
//! [`MessageContent::Parts`](crate::kits::support::model_config::MessageContent::Parts)).
//! No row thinks.
//!
//! # Loading
//!
//! [`load_construct`](crate::data::builds::BuildFactory::load_construct)
//! resolves a name to a deferred model carrying [`MllamaConstructConfig`],
//! brings every file local through the cache, and reads the checkpoint into
//! its geometry through
//! [`load_mllama_tensors`](super::interop::transformers::load_mllama_tensors).
//! The tokenizer, generation and preprocessor files are handed back as
//! paths, unread.

#[cfg(feature = "store")]
mod construct;
mod prefabs;
#[cfg(feature = "store")]
mod providers;

#[cfg(feature = "store")]
pub use construct::*;
#[cfg(feature = "store")]
pub use providers::*;
