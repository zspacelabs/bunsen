//! # Qwen3.5
//!
//! The dense Qwen3.5 language models (their text models), as `transformers`'
//! `Qwen3_5TextModel` defines them: a hybrid
//! [`DecoderStack`](crate::blocks::transformers::decoders::stack::DecoderStack)
//! whose layers are mostly linear attention, a
//! [`GatedDeltaNet`](crate::blocks::transformers::mixers::GatedDeltaNet), and
//! every few full attention, with QK-norm, a sigmoid gate on its output and
//! a rotary embedding over a quarter of each head; a `SwiGLU` in every
//! layer, and `1 + w` RMS norms. The hybrid line's contract,
//! [`HybridLmContractConfig`](crate::kits::language::generation::hybrid_lm::HybridLmContractConfig),
//! at its defaults, builds it as an
//! [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel).
//!
//! With [`moe`](crate::kits::language::generation::hybrid_lm::HybridLmContractConfig::moe),
//! it is `transformers`' `Qwen3_5MoeTextModel`: every layer's `SwiGLU` a
//! [`SparseMoe`](crate::blocks::transformers::moe::sparse::SparseMoe), a
//! top-k router over packed experts beside a gated shared expert
//! ([`LmSparseMoeConfig`](crate::blocks::transformers::models::language_decoder::LmSparseMoeConfig)).
//!
//! - [`qwen3_5_config`](crate::kits::language::generation::hybrid_lm::interop::transformers::qwen3_5_config):
//!   the contract, with Qwen3.5's policy stated, read from a `config.json`;
//!   [`pretrained`]'s builds read theirs so. The state-dict names are
//!   [`qwen3_5_rekey`](crate::kits::language::generation::hybrid_lm::interop::transformers::qwen3_5_rekey)'s
//!   (a multimodal checkpoint's text model, its vision tower and
//!   multi-token-prediction head dropped).
//! - Decoding: the model, with its linear-attention layers, is a
//!   [`StackedLm`](crate::kits::support::decoding::StackedLm), its decode state
//!   its stack's
//!   [`DecoderStackCache`](crate::blocks::transformers::decoders::stack::DecoderStackCache):
//!   a KV cache for the full-attention layers, and a
//!   [`DeltaNetState`](crate::ops::transformers::linear_attention::DeltaNetState)
//!   for each linear one. A prefill runs the delta rule a chunk at a time, a
//!   decode step one position.
//! - [`Qwen3_5Construct`]: a model with the positions it was trained on and its
//!   checkpoint's tokenizer and template files, unread.
//! - [`pretrained`] (features `store` and `cache`): the named checkpoints,
//!   `qwen/qwen3.5-0.8b` the default, and the factory that loads one.
//!
//! A tokenizer and a chat template are not part of the kit; the searches are
//! [`kits::support::decoding`](crate::kits::support::decoding)'s.

pub mod pretrained;
#[cfg(feature = "store")]
pub use pretrained::{
    CHAT_TEMPLATE,
    GENERATION_CONFIG,
    Qwen3_5Construct,
    TOKENIZER,
    TOKENIZER_CONFIG,
};

#[cfg(all(test, feature = "store"))]
mod toy_tests;
