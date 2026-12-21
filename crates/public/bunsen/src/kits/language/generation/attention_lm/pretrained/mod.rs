//! # Pretrained attention language models
//!
//! From a model's name to a loaded [`AttentionLmConstruct`],
//! through the data layer's build machinery
//! ([`data::builds`](crate::data::builds)). The whole module needs the
//! `store` and `cache` features.
//!
//! # The indexes
//!
//! The kit has three, one per upstream layout, each with its own catalog
//! contract and default: Llama's, Qwen3's and `OLMoE`'s. Every loader tags
//! its rows with the kit's name, [`ATTENTION_LM_KIT`].
//!
//! ## Llama
//!
//! [`default_llama_factory`] is the index a caller holds, over its catalog
//! rows: the built-in catalog's builds of [`LLAMA_CATALOG_CONTRACT`], each read
//! into an
//! [`AttentionLmContractConfig`](crate::kits::language::generation::attention_lm::AttentionLmContractConfig)
//! from its `config.json`; each is a `transformers` checkpoint from Meta's
//! `meta-llama/` repos, its `config.json`, `tokenizer.json`,
//! `tokenizer_config.json` and `generation_config.json`. Each repo is gated:
//! its license must be accepted on the Hugging Face Hub, by the account whose
//! token the fetch sends.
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
//! ## Qwen3
//!
//! [`default_qwen3_factory`] is the index a caller holds, over its catalog
//! rows: the built-in catalog's builds of [`QWEN3_CATALOG_CONTRACT`], each read
//! into an
//! [`AttentionLmContractConfig`](crate::kits::language::generation::attention_lm::AttentionLmContractConfig)
//! from its `config.json`; each is a `transformers` checkpoint (bf16), its
//! `config.json`, `tokenizer.json`, `tokenizer_config.json` and
//! `generation_config.json`:
//!
//! - `qwen/qwen3-0.6b` (`qwen3-0.6b`): the default, 1.5 GB.
//! - `qwen/qwen3-1.7b`, `qwen/qwen3-4b`: the larger chat models, 4.1 and 8.0
//!   GB.
//! - `qwen/qwen3-0.6b-base`, `qwen/qwen3-1.7b-base`, `qwen/qwen3-4b-base`: the
//!   pretrained models before chat tuning.
//! - `qwen/qwen3-4b-instruct-2507`, `qwen/qwen3-4b-thinking-2507`: `Qwen3-4B`'s
//!   2507 builds, non-thinking and thinking, the `qwen3-4b` geometry with a
//!   rotary base of 5 * 10^6.
//! - `qwen/qwen3-8b`, `qwen/qwen3-8b-base`: the 8B chat and pretrained models,
//!   16.4 GB, whose head is their own. In bf16 they fit one 24 GB device; in
//!   f32 they do not.
//! - `qwen/qwen3-30b-a3b`, `qwen/qwen3-30b-a3b-base`,
//!   `qwen/qwen3-30b-a3b-instruct-2507`, `qwen/qwen3-30b-a3b-thinking-2507`,
//!   `qwen/qwen3-coder-30b-a3b-instruct`: the mixtures of experts, 128 experts
//!   of which 8 run per token (3B parameters active of 30B), 61 GB in bf16, 122
//!   GB in f32: past one device, so a CPU target.
//! - `qwen/qwen3-235b-a22b` and `qwen/qwen3-coder-480b-a35b-instruct`: the
//!   larger mixtures of experts, 470 and 960 GB in bf16, past a workstation's
//!   memory: rows whose checkpoints are checked from their shards' headers.
//! - `qwen/qwen3-4b-saferl`: `Qwen3-4B` tuned for safety by reinforcement
//!   learning, 8.0 GB.
//! - `qwen/qwen3guard-gen-0.6b`, `qwen/qwen3guard-gen-4b`,
//!   `qwen/qwen3guard-gen-8b`: safety moderation on the 0.6B, 4B and 8B
//!   geometries (the 8B's head its own). Their chat template asks the model to
//!   rate the last turn, a prompt or a reply: `Safety: Safe`, `Unsafe` or
//!   `Controversial`, and the categories it falls under.
//!
//! ## `OLMoE`
//!
//! [`default_olmoe_factory`] is the index of the `OLMoE` mixtures of
//! experts, the built-in catalog's builds of [`OLMOE_CATALOG_CONTRACT`],
//! each read into an
//! [`AttentionLmContractConfig`](crate::kits::language::generation::attention_lm::AttentionLmContractConfig)
//! from its `config.json`; each a `transformers` `OLMoE` checkpoint in shards
//! (bf16, the 0125 base's f32), with its `config.json`,
//! `generation_config.json`, `tokenizer.json` and `tokenizer_config.json`:
//!
//! - `allenai/olmoe/olmoe-1b-7b-0924`, the base model, and its `-sft` and
//!   `-instruct`;
//! - `allenai/olmoe/olmoe-1b-7b-0125`, the base model, and its `-dpo` and
//!   `-instruct`, the default.
//!
//! A repo's other branches are its row's revisions: the 0924 base's
//! training checkpoints (`step<n>-tokens<m>B`), the 0125 base's stage-2
//! ingredients, the chat models' variants and RL steps.
//!
//! Every file of a catalog row is pinned to its digest and fetched from a
//! fixed revision of its Hugging Face repo.
//!
//! # Presets
//!
//! A construct carries the [`LmPolicy`](crate::kits::support::construct::LmPolicy) its presets
//! resolved to: its
//! [`GenerationPolicy`](crate::kits::support::model_config::GenerationPolicy),
//! for a chat driver.
//!
//! ## Llama
//!
//! Every row's base holds what its `generation_config.json`
//! names (the stop tokens, and the sampling) and, for a chat or guard row,
//! its `tokenizer_config.json`'s chat template, probed when the catalog is
//! built. No row thinks: each is fixed at `[no-thinking]`. A pretrained row
//! has no chat template. Guard 3 1B's template reads each message's content
//! as a list of typed parts, which its base names
//! ([`MessageContent::Parts`](crate::kits::support::model_config::MessageContent::Parts)).
//!
//! ## Qwen3
//!
//! Every row's base holds what its `generation_config.json`
//! names (the stop tokens, and the sampling), probed when the catalog is
//! built. The hybrid chat models (`qwen3-0.6b` through `qwen3-8b`, and
//! `qwen3-4b-saferl`) are the catalog's `hybrid` family, with a
//! `thinking-mode` axis: `[thinking]`, the default (the chat template's own,
//! which the validation crate checks), and `[no-thinking]`, which switches
//! the template's `enable_thinking` off and samples at the card's
//! non-thinking settings. The pretrained models, the guard models and the
//! fixed-mode 2507 builds have no axis.
//!
//! ## `OLMoE`
//!
//! Every `OLMoE` row's base holds its `generation_config.json`: the stop
//! token 50279 and the argmax; the chat rows' also their
//! `tokenizer_config.json`'s chat template.
//!
//! # Loading
//!
//! [`load_construct`](crate::data::builds::BuildFactory::load_construct)
//! resolves a name to a deferred model carrying its layout's construct config
//! ([`LlamaConstructConfig`], [`Qwen3ConstructConfig`] or
//! [`OlmoeConstructConfig`]), brings every file local through the cache, and
//! reads the checkpoint into its geometry through
//! [`TransformersLmKit::load`](crate::kits::support::pretrained::TransformersLmKit::load), under the layout's rekey.
//! The tokenizer and generation files are handed back as paths, unread: the
//! kit's model is ids in and logits out.

#[cfg(feature = "store")]
mod construct;
#[cfg(feature = "store")]
mod providers;

#[cfg(feature = "store")]
pub use construct::*;
#[cfg(feature = "store")]
pub use providers::*;
