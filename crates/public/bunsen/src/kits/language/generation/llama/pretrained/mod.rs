//! # Pretrained Llama models
//!
//! From a model's name to a loaded [`LlamaConstruct`],
//! through the data layer's pretrained machinery
//! ([`data::pretrained`](crate::data::pretrained)). The whole module needs the
//! `store` and `cache` features.
//!
//! # The index
//!
//! [`default_llama_factory`] is the index a caller holds, over two providers.
//! First the catalog rows, the built-in catalog's builds of
//! [`LLAMA_CATALOG_CONTRACT`], whose geometries are
//! [`LlamaContractConfig`](crate::kits::language::generation::llama::LlamaContractConfig)'s
//! prefabs'; each is a `transformers` checkpoint from Meta's `meta-llama/`
//! repos, its `config.json`, `tokenizer.json`, `tokenizer_config.json` and
//! `generation_config.json`. Each repo is gated: its license must be accepted
//! on the Hugging Face Hub, by the account whose token the fetch sends.
//!
//! - `meta/llama/llama-3.2-1b-instruct` (`llama-3.2-1b-instruct`): the default,
//!   2.5 GB; `llama-3.2-3b-instruct`, 6.4 GB; and their pretrained models,
//!   `llama-3.2-1b` and `llama-3.2-3b`. Their heads are tied to the embedding.
//! - `llama-3.1-8b-instruct`, `llama-3.1-8b`, and Llama 3's
//!   `llama-3-8b-instruct` and `llama-3-8b`: 16.1 GB, which in bf16 fit one 24
//!   GB device and in f32 do not. Llama 3 was trained on 8192 positions; 3.1
//!   and 3.2 reach 131072 through NTK-by-parts rotary scaling.
//! - `llama-2-7b-chat`, `llama-2-7b`, `llama-2-13b-chat`, `llama-2-13b`: Llama
//!   2's multi-head models, 4096 positions and 32000 tokens, 13.5 and 26.0 GB
//!   (stored in f16, which is widened on load).
//! - `llama-guard-3-1b`, `llama-guard-3-8b`: safety moderation on Llama 3.2 1B
//!   (with a head of its own) and Llama 3.1 8B. Their chat template asks the
//!   model to rate the conversation's last turn `safe` or `unsafe`, with the
//!   categories it falls under (`S1` to `S14`).
//!
//! Then `hf:org/repo` names any Hugging Face repo in `transformers`'
//! `LlamaForCausalLM` layout: its safetensors checkpoint (one file or
//! shards), its `config.json`, which gives the geometry
//! ([`llama_config_from_str`](super::interop::transformers::llama_config_from_str)), and
//! those of its tokenizer and generation files it has.
//!
//! Every file of a catalog row is pinned to its digest and fetched from a
//! fixed revision of its Hugging Face repo.
//!
//! # Presets
//!
//! A construct carries the [`LmPolicy`](crate::kits::support::construct::LmPolicy) its presets
//! resolved to: its
//! [`GenerationPolicy`](crate::kits::support::model_config::GenerationPolicy),
//! for a chat driver. Every row's base holds what its `generation_config.json`
//! names (the stop tokens, and the sampling) and, for a chat or guard row,
//! its `tokenizer_config.json`'s chat template, probed when the catalog is
//! built. No row thinks: each is fixed at `[no-thinking]`. A pretrained row
//! has no chat template. Guard 3 1B's template reads each message's content
//! as a list of typed parts, which its base names
//! ([`MessageContent::Parts`](crate::kits::support::model_config::MessageContent::Parts)). An `hf:` repo's files are probed into its base when
//! it loads.
//!
//! # Loading
//!
//! [`load_construct`](crate::data::builds::BuildFactory::load_construct)
//! resolves a name to a deferred model carrying [`LlamaConstructConfig`],
//! brings every file local through the cache, and reads the checkpoint into its
//! geometry through
//! [`load_llama_tensors`](super::interop::transformers::load_llama_tensors).
//! The tokenizer and generation files are handed back as paths, unread: the
//! kit's model is ids in and logits out.

#[cfg(feature = "store")]
mod construct;
mod prefabs;
#[cfg(feature = "store")]
mod providers;

#[cfg(feature = "store")]
pub use construct::*;
#[cfg(feature = "store")]
pub use providers::*;
