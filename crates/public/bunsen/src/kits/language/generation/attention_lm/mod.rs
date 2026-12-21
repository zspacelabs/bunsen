//! # Attention language models
//!
//! The softmax-attention decoder line: decoder-only language models whose
//! every layer is grouped-query causal self-attention under a rotary
//! embedding, then a `SwiGLU` or a sparse mixture of experts, each sublayer
//! after an RMS norm. One contract, [`AttentionLmContractConfig`], builds
//! them all as an attention-only
//! [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel),
//! out of the shared
//! [`CausalSelfAttention`](crate::blocks::transformers::attention::csa::CausalSelfAttention),
//! [`BunsenGatedMlp`](crate::blocks::mlp::BunsenGatedMlp),
//! [`SparseMoe`](crate::blocks::transformers::moe::sparse::SparseMoe) and
//! [`RotaryEmbedding`](crate::blocks::transformers::embedding::RotaryEmbedding).
//!
//! Its defaults are `transformers`' `LlamaConfig`'s, the line's base, with
//! every feature off. What varies along the line is the contract's policy:
//!
//! - the query/key normalization
//!   ([`qk_norm`](AttentionLmContractConfig::qk_norm)): none (`LlamaConfig`),
//!   per head before the rotary embedding (`Qwen3Config`), or over each
//!   projection's whole width (`OlmoeConfig`);
//! - the experts ([`moe`](AttentionLmContractConfig::moe)) and the layers that
//!   take them ([`is_sparse`](AttentionLmContractConfig::is_sparse)): none,
//!   some (`Qwen3MoeConfig`), or every layer (`OlmoeConfig`);
//! - the rotary base and scaling, the norm epsilons, and whether the head is
//!   the embedding.
//!
//! Decoding: the model is a
//! [`StackedLm`](crate::kits::support::decoding::StackedLm), its decode state
//! its stack's
//! [`DecoderStackCache`](crate::blocks::transformers::decoders::stack::DecoderStackCache),
//! so [`decode_cached`](crate::kits::support::decoding::decode_cached) decodes
//! it under any search.
//!
//! - [`interop`]: its checkpoints' ecosystems: [`interop::transformers`], a
//!   reader per upstream layout (Llama, Qwen3 and its mixture of experts,
//!   `OLMoE`) of a `config.json` into the contract, and the state-dict names.
//! - [`AttentionLmConstruct`]: a model with the positions it was trained on and
//!   its checkpoint's tokenizer and generation files, unread.
//! - [`pretrained`] (features `store` and `cache`): the named checkpoints, one
//!   index per upstream layout (Llama 2 to 3.2 and Llama Guard 3, Qwen3 and its
//!   mixtures of experts, `OLMoE`), each with its default, and the factories
//!   that load one.
//!
//! A tokenizer and a chat template are not part of the kit; the searches are
//! [`kits::support::decoding`](crate::kits::support::decoding)'s.

mod contract;

pub mod interop;
pub mod pretrained;

pub use contract::*;
#[cfg(feature = "store")]
pub use pretrained::{
    AttentionLmConstruct,
    GENERATION_CONFIG,
    TOKENIZER,
    TOKENIZER_CONFIG,
};

#[cfg(all(test, feature = "store"))]
mod llama_toy_tests;
#[cfg(all(test, feature = "store"))]
mod olmoe_toy_tests;
#[cfg(all(test, feature = "store"))]
mod qwen3_toy_tests;
