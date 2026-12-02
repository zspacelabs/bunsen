//! # Pretrained `OLMo`-family models
//!
//! From a model's name to a loaded [`OlmoConstruct`], through the data
//! layer's pretrained machinery ([`data::pretrained`](crate::data::pretrained)).
//! The whole module needs the `store` and `cache` features.
//!
//! # The index
//!
//! [`default_olmicro_factory`] is the index a caller holds, over two providers.
//! First the catalog rows, the built-in catalog's builds of
//! [`OLMICRO_CATALOG_CONTRACT`], whose geometries are
//! [`OlmicroContractConfig`](crate::kits::language::generation::olmo::OlmicroContractConfig)'s
//! prefabs'; each is a `transformers` Olmicro checkpoint in bf16, one
//! `model.safetensors`, with its `config.json`, `tokenizer.json` and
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
//! Then `hf:org/repo` names any Hugging Face repo in a `transformers`
//! Olmicro's layout: its safetensors checkpoint (one file or shards), its
//! `config.json`, which gives the geometry
//! ([`olmicro_config_from_path`](super::interop::transformers::olmicro_config_from_path)),
//! and those of its tokenizer files it has.
//!
//! Every file of a catalog row is pinned to its digest and fetched from a
//! fixed revision.
//!
//! # Presets
//!
//! The models are base models: no chat template, no `generation_config.json`.
//! Every row's base holds its `config.json` read as the generation config
//! `transformers` derives from it: the stop token its `eos_token_id` names,
//! `<|endoftext|>`, and the argmax, probed when the catalog is built. A chat
//! refuses them; they continue text.
//!
//! # Loading
//!
//! [`load_construct`](crate::data::builds::BuildFactory::load_construct)
//! resolves a name to a deferred model carrying [`OlmicroConstructConfig`],
//! brings every file local through the cache, and reads the checkpoint into
//! its geometry through
//! [`load_olmicro`](super::interop::transformers::load_olmicro).
//! The tokenizer files are handed back as paths, unread: the kit's model is
//! ids in and logits out.

#[cfg(feature = "store")]
mod construct;
mod prefabs;
#[cfg(feature = "store")]
mod providers;

#[cfg(feature = "store")]
pub use construct::*;
#[cfg(feature = "store")]
pub use providers::*;
