//! # Pretrained hybrid language models
//!
//! From a model's name to a loaded [`HybridLmConstruct`], through the data
//! layer's build machinery ([`data::builds`](crate::data::builds)). The whole
//! module needs the `store` and `cache` features.
//!
//! # The indexes
//!
//! The kit has two, one per upstream layout, each with its own catalog
//! contract and default: Qwen3.5's and Olmicro's. Every loader tags its rows
//! with the kit's name, [`HYBRID_LM_KIT`].
//!
//! ## Qwen3.5
//!
//! [`default_qwen3_5_factory`] is the index a caller holds, over its catalog
//! rows: the built-in catalog's builds of [`QWEN3_5_CATALOG_CONTRACT`], each
//! read into a [`HybridLmContractConfig`](crate::kits::language::generation::hybrid_lm::HybridLmContractConfig) from its `config.json`;
//! each is a `transformers` checkpoint in
//! bf16 (a `Qwen3_5ForConditionalGeneration`'s, whose text model alone is
//! loaded), its `config.json`, `tokenizer.json` and `tokenizer_config.json`,
//! and a chat model's `chat_template.jinja`:
//!
//! - `qwen/qwen3.5-0.8b`, `-2b`, `-4b` and `-9b`, and their `-base` builds;
//!   `qwen/qwen3.5-0.8b` is the default;
//! - `qwen/qwen3.5-27b`, which no card holds in bf16;
//! - `qwen/qwen3.5-35b-a3b` and its `-base`: the mixture of experts, 256
//!   experts of which 8 run per token (3B parameters active of 35B), 72 GB in
//!   bf16, which no card holds;
//! - `qwen/qwen3.5-122b-a10b` and `qwen/qwen3.5-397b-a17b`: the larger mixtures
//!   of experts, 250 and 807 GB in bf16, past a workstation's memory: rows
//!   whose checkpoints are checked from their shards' headers.
//!
//! ## Olmicro
//!
//! [`default_olmicro_factory`] is the index of Ai2's Olmicro base models, the
//! built-in catalog's builds of [`OLMICRO_CATALOG_CONTRACT`], each read into a
//! [`HybridLmContractConfig`](crate::kits::language::generation::hybrid_lm::HybridLmContractConfig)
//! from its `config.json`; each is a `transformers` Olmicro checkpoint in
//! bf16, one `model.safetensors`, with its `config.json`, `tokenizer.json` and
//! `tokenizer_config.json`:
//!
//! - `allenai/olmicro/olmicro-275m-base`, `-450m-base`, `-810m-base`,
//!   `-1.4b-base` and `-2.7b-base`; the 275M is the default.
//!
//! Each row also names its training checkpoints, the repo's
//! `stage<k>-step<n>` branches, as revisions:
//! `olmicro-275m-base@stage1-step0161186` is the 275M at the end of its
//! pretraining ([`data::catalog::revisions`](crate::data::catalog::revisions)).
//!
//! Every file of a catalog row is pinned to its digest and fetched from a
//! fixed revision.
//!
//! # Presets
//!
//! A construct carries the [`LmPolicy`](crate::kits::support::construct::LmPolicy) its presets
//! resolved to.
//!
//! ## Qwen3.5
//!
//! The dense repos have no `generation_config.json`: every row's
//! base holds its `tokenizer_config.json`'s stop tokens (its `eos_token`, and
//! a chat row's `<|endoftext|>`) and its chat template, probed when the
//! catalog is built; a chat row's family adds the model card's sampling under
//! its `thinking-mode` axis, by default what the row's own template does
//! unset: `qwen3.5-thinking` (the 4B and up) thinks, `qwen3.5-small` (the 0.8B
//! and 2B) answers at once.
//!
//! ## Olmicro
//!
//! The Olmicro models are base models: no chat template, no
//! `generation_config.json`. Every row's base holds its `config.json` read as
//! the generation config `transformers` derives from it: the stop token its
//! `eos_token_id` names, `<|endoftext|>`, and the argmax, probed when the
//! catalog is built. A chat refuses them; they continue text.
//!
//! # Loading
//!
//! [`load_construct`](crate::data::builds::BuildFactory::load_construct)
//! resolves a name to a deferred model carrying its layout's construct config
//! ([`Qwen3_5ConstructConfig`] or [`OlmicroConstructConfig`]), brings every
//! file local through the cache, and reads the checkpoint into its geometry
//! through
//! [`TransformersLmKit::load`](crate::kits::support::pretrained::TransformersLmKit::load), under the layout's rekey.
//! The tokenizer and template files are handed back as paths, unread: the
//! kit's model is ids in and logits out.

#[cfg(feature = "store")]
mod construct;
#[cfg(feature = "store")]
mod providers;

#[cfg(feature = "store")]
pub use construct::*;
#[cfg(feature = "store")]
pub use providers::*;
