//! # `OLMo`
//!
//! Ai2's `OLMo` family of decoders. Its first members are the Olmicro base
//! models, 275M to 2.7B, as their checkpoints' `transformers` remote code
//! (`OlmicroForCausalLM`) defines them: a hybrid
//! [`DecoderStack`](crate::blocks::transformers::decoders::stack::DecoderStack)
//! whose layers are mostly linear attention, a
//! [`GatedDeltaNet`](crate::blocks::transformers::mixers::GatedDeltaNet)
//! whose write strength may reach 2, and every few full attention with a
//! per-head QK-norm, a sigmoid gate per output channel, and no positional
//! encoding (`NoPE`). Every layer has a `SwiGLU`, and every sublayer an RMS
//! norm before and after it (peri-norm); the embedding is scaled, then
//! normalized. The hybrid line's contract,
//! [`HybridLmContractConfig`](crate::kits::language::generation::hybrid_lm::HybridLmContractConfig),
//! with Olmicro's policy, builds it as an
//! [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel).
//!
//! - [`olmicro_config`](crate::kits::language::generation::hybrid_lm::interop::transformers::olmicro_config):
//!   the contract, with Olmicro's policy stated, read from a `config.json`;
//!   [`pretrained`]'s builds read theirs so. The state-dict names are
//!   [`olmicro_rekey`](crate::kits::language::generation::hybrid_lm::interop::transformers::olmicro_rekey)'s,
//!   its separate query, key and value projections and convolutions joined at
//!   load.
//! - Decoding: the model, with its linear-attention layers, is a
//!   [`StackedLm`](crate::kits::support::decoding::StackedLm), its decode state
//!   its stack's
//!   [`DecoderStackCache`](crate::blocks::transformers::decoders::stack::DecoderStackCache):
//!   a KV cache for the full-attention layers, and a
//!   [`DeltaNetState`](crate::ops::transformers::linear_attention::DeltaNetState)
//!   for each linear one.
//! - [`OlmoConstruct`]: a model with the positions it was trained on and its
//!   checkpoint's tokenizer files, unread.
//! - [`pretrained`] (features `store` and `cache`): the named checkpoints,
//!   `allenai/olmicro/olmicro-275m-base` the default, their other branches as
//!   revisions, and the factory that loads one.
//!
//! A tokenizer is not part of the kit; the searches are
//! [`kits::support::decoding`](crate::kits::support::decoding)'s.

pub mod pretrained;
#[cfg(feature = "store")]
pub use pretrained::{
    OlmoConstruct,
    TOKENIZER,
    TOKENIZER_CONFIG,
};

#[cfg(all(test, feature = "store"))]
mod olmicro_toy_tests;
