//! # Llama
//!
//! The Llama decoder-only language model, as `transformers`' `LlamaModel`
//! defines it: causal self-attention, multi-head (Llama 2 7B and 13B) or
//! grouped-query (Llama 3), with no QK-norm, under a rotary embedding, scaled
//! for long contexts from Llama 3.1 on (NTK-by-parts,
//! [`RopeScaling::NtkByParts`](crate::blocks::transformers::embedding::RopeScaling::NtkByParts),
//! `rope_type: llama3`; a `LlamaForCausalLM` may also carry `YaRN`);
//! a `SwiGLU` feed-forward; and a head of its own or tied to the embedding
//! (Llama 3.2 1B and 3B). The softmax-attention line's contract,
//! [`AttentionLmContractConfig`](crate::kits::language::generation::attention_lm::AttentionLmContractConfig),
//! at its defaults (no QK-norm, no experts), builds it as an attention-only
//! [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel),
//! out of the shared
//! [`CausalSelfAttention`](crate::blocks::transformers::attention::csa::CausalSelfAttention),
//! [`BunsenGatedMlp`](crate::blocks::mlp::BunsenGatedMlp) and
//! [`RotaryEmbedding`](crate::blocks::transformers::embedding::RotaryEmbedding),
//! which decodes through a [`KVCache`](crate::ops::transformers::attention::KVCache).
//!
//! - [`llama_config`](crate::kits::language::generation::attention_lm::interop::transformers::llama_config):
//!   the policy the model is built from, an
//!   [`AttentionLmContractConfig`](crate::kits::language::generation::attention_lm::AttentionLmContractConfig)
//!   read from a `LlamaForCausalLM`'s `config.json`, as [`pretrained`]'s
//!   builds read it; the state-dict names are the Llama line's
//!   ([`attention_lm::interop::transformers`](crate::kits::language::generation::attention_lm::interop::transformers)).
//! - Decoding: the model is a
//!   [`StackedLm`](crate::kits::support::decoding::StackedLm), its decode state
//!   its stack's
//!   [`DecoderStackCache`](crate::blocks::transformers::decoders::stack::DecoderStackCache),
//!   so [`decode_cached`](crate::kits::support::decoding::decode_cached)
//!   decodes it under any search.
//! - [`LlamaConstruct`]: a model with the positions it was trained on and its
//!   checkpoint's tokenizer and generation files, unread.
//! - [`pretrained`] (features `store` and `cache`): the named checkpoints,
//!   Llama 2 to 3.2 and Llama Guard 3, `meta/llama-3.2-1b-instruct` the
//!   default, and the factory that loads one.
//!
//! A tokenizer and a chat template are not part of the kit; the searches are
//! [`kits::support::decoding`](crate::kits::support::decoding)'s.

pub mod pretrained;
#[cfg(feature = "store")]
pub use pretrained::{
    GENERATION_CONFIG,
    LlamaConstruct,
    TOKENIZER,
    TOKENIZER_CONFIG,
};

#[cfg(all(test, feature = "store"))]
mod toy_tests;
