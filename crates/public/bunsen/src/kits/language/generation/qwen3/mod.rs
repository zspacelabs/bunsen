//! # Qwen3
//!
//! The Qwen3 decoder-only language model, as `transformers`' `Qwen3Model`
//! defines it: grouped-query causal self-attention with per-head query/key
//! RMS normalization before a rotary embedding, a `SwiGLU` feed-forward, and a
//! head tied to the embedding or a linear map of its own
//! (`tie_word_embeddings`). A [`Qwen3ContractConfig`] builds it as an
//! attention-only [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel),
//! out of the shared
//! [`CausalSelfAttention`](crate::blocks::transformers::attention::csa::CausalSelfAttention),
//! [`BunsenGatedMlp`](crate::blocks::mlp::BunsenGatedMlp) and
//! [`RotaryEmbedding`](crate::blocks::transformers::embedding::RotaryEmbedding),
//! which decodes through a [`KVCache`](crate::ops::transformers::attention::KVCache).
//!
//! It is the model of the dense Qwen3 checkpoints up to 8B: `Qwen3-0.6B`,
//! `Qwen3-1.7B`, `Qwen3-4B`, their `-Base` builds and `Qwen3-4B`'s `2507`
//! builds, `Qwen3-4B-SafeRL`, and `Qwen3Guard-Gen-0.6B` and `-4B`, whose heads
//! are tied, and `Qwen3-8B`, its `-Base` and `Qwen3Guard-Gen-8B`, whose head is
//! its own. It is also the model of any dense Qwen3 an `hf:` repo holds, and
//! the text model of
//! [`kits::speech::asr::qwen3_asr`](crate::kits::speech::asr::qwen3_asr).
//!
//! With [`moe`](Qwen3ContractConfig::moe), it is `transformers`'
//! `Qwen3MoeModel`: its layers' `SwiGLU` a
//! [`SparseMoe`](crate::blocks::transformers::moe::sparse::SparseMoe) (a
//! top-k router over packed experts), but in the layers
//! [`Qwen3SparseMoeConfig`] keeps dense. Its checkpoints store the experts
//! one tensor per expert, stacked at load.
//!
//! - [`Qwen3ContractConfig`]: the policy the model,
//!   [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel),
//!   is built from; [`pretrained`]'s builds read it from their `config.json`.
//! - Decoding: the model is a
//!   [`StackedLm`](crate::kits::support::decoding::StackedLm), its decode state
//!   its stack's
//!   [`DecoderStackCache`](crate::blocks::transformers::decoders::stack::DecoderStackCache),
//!   so [`decode_cached`](crate::kits::support::decoding::decode_cached)
//!   decodes it under any search.
//! - [`Qwen3Construct`]: a model with the positions it was trained on and its
//!   checkpoint's tokenizer and generation files, unread.
//! - [`interop`]: its checkpoints' ecosystems: [`interop::transformers`], a
//!   `Qwen3ForCausalLM`'s or `Qwen3MoeForCausalLM`'s `config.json` and
//!   state-dict names, and loading it (feature `store`).
//! - [`pretrained`] (features `store` and `cache`): the named checkpoints,
//!   `qwen/qwen3-0.6b` the default, and the factory that loads one.
//!
//! A tokenizer and a chat template are not part of the kit; the searches are
//! [`kits::support::decoding`](crate::kits::support::decoding)'s.

mod contract;

pub mod interop;

pub mod pretrained;
pub use contract::*;
#[cfg(feature = "store")]
pub use pretrained::{
    GENERATION_CONFIG,
    Qwen3Construct,
    TOKENIZER,
    TOKENIZER_CONFIG,
};

#[cfg(all(test, feature = "store"))]
mod toy_tests;
