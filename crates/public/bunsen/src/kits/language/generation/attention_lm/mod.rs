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

mod contract;

pub mod interop;

pub use contract::*;
