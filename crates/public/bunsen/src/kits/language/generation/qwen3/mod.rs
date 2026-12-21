//! # Qwen3
//!
//! The Qwen3 decoder-only language model, as `transformers`' `Qwen3Model`
//! defines it: grouped-query causal self-attention with per-head query/key
//! RMS normalization before a rotary embedding, a `SwiGLU` feed-forward, and a
//! head tied to the embedding or a linear map of its own
//! (`tie_word_embeddings`). The softmax-attention line's contract,
//! [`AttentionLmContractConfig`](crate::kits::language::generation::attention_lm::AttentionLmContractConfig),
//! with its QK-norm before the rotary embedding
//! ([`QkNormPlacement::BeforeRope`](crate::blocks::transformers::attention::csa::QkNormPlacement::BeforeRope)),
//! builds it as an attention-only
//! [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel),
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
//! its own. It is also the text model of
//! [`kits::speech::asr::qwen3_asr`](crate::kits::speech::asr::qwen3_asr).
//!
//! With [`moe`](crate::kits::language::generation::attention_lm::AttentionLmContractConfig::moe),
//! it is `transformers`' `Qwen3MoeModel`: its layers' `SwiGLU` a
//! [`SparseMoe`](crate::blocks::transformers::moe::sparse::SparseMoe) (a
//! top-k router over packed experts), but in the layers
//! [`is_sparse`](crate::kits::language::generation::attention_lm::AttentionLmContractConfig::is_sparse)
//! keeps dense. Its checkpoints store the experts one tensor per expert,
//! stacked at load.
//!
//! - [`qwen3_config`](crate::kits::language::generation::attention_lm::interop::transformers::qwen3_config):
//!   the policy the model,
//!   [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel),
//!   is built from, an
//!   [`AttentionLmContractConfig`](crate::kits::language::generation::attention_lm::AttentionLmContractConfig)
//!   read from a `Qwen3ForCausalLM`'s or `Qwen3MoeForCausalLM`'s
//!   `config.json`, as [`pretrained`]'s builds read it; the state-dict names
//!   are the Llama line's
//!   ([`attention_lm::interop::transformers`](crate::kits::language::generation::attention_lm::interop::transformers)).
//! - Decoding: the model is a
//!   [`StackedLm`](crate::kits::support::decoding::StackedLm), its decode state
//!   its stack's
//!   [`DecoderStackCache`](crate::blocks::transformers::decoders::stack::DecoderStackCache),
//!   so [`decode_cached`](crate::kits::support::decoding::decode_cached)
//!   decodes it under any search.
//! - [`Qwen3Construct`]: a model with the positions it was trained on and its
//!   checkpoint's tokenizer and generation files, unread.
//! - [`pretrained`] (features `store` and `cache`): the named checkpoints,
//!   `qwen/qwen3-0.6b` the default, and the factory that loads one.
//!
//! A tokenizer and a chat template are not part of the kit; the searches are
//! [`kits::support::decoding`](crate::kits::support::decoding)'s.

pub mod pretrained;
#[cfg(feature = "store")]
pub use pretrained::{
    GENERATION_CONFIG,
    Qwen3Construct,
    TOKENIZER,
    TOKENIZER_CONFIG,
};

#[cfg(all(test, feature = "store"))]
mod toy_tests;
