//! # Llama
//!
//! The Llama decoder-only language model, as `transformers`' `LlamaModel`
//! defines it: causal self-attention, multi-head (Llama 2 7B and 13B) or
//! grouped-query (Llama 3), with no QK-norm, under a rotary embedding, scaled
//! for long contexts from Llama 3.1 on (NTK-by-parts,
//! [`RopeScaling::NtkByParts`](crate::blocks::transformers::embedding::RopeScaling::NtkByParts),
//! `rope_type: llama3`; a `LlamaForCausalLM` may also carry `YaRN`);
//! a `SwiGLU` feed-forward; and a head of its own or tied to the embedding
//! (Llama 3.2 1B and 3B). A [`LlamaContractConfig`] builds it as an
//! attention-only [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel),
//! out of the shared
//! [`CausalSelfAttention`](crate::blocks::transformers::attention::csa::CausalSelfAttention),
//! [`BunsenGatedMlp`](crate::blocks::mlp::BunsenGatedMlp) and
//! [`RotaryEmbedding`](crate::blocks::transformers::embedding::RotaryEmbedding),
//! which decodes through a [`KVCache`](crate::ops::transformers::attention::KVCache).
//!
//! - [`LlamaContractConfig`]: the policy the model is built from.
//! - Decoding: the model is a
//!   [`StackedLm`](crate::kits::support::decoding::StackedLm), its decode state
//!   its stack's
//!   [`DecoderStackCache`](crate::blocks::transformers::decoders::stack::DecoderStackCache),
//!   so [`decode_cached`](crate::kits::support::decoding::decode_cached)
//!   decodes it under any search.
//! - [`interop`]: its checkpoints' ecosystems: [`interop::transformers`], a
//!   `LlamaForCausalLM`'s `config.json` and state-dict names, and loading it
//!   (feature `store`).
//!
//! A tokenizer and a chat template are not part of the kit; the searches are
//! [`kits::support::decoding`](crate::kits::support::decoding)'s.

mod contract;

pub mod interop;

pub use contract::*;

#[cfg(all(test, feature = "store"))]
mod toy_tests;
