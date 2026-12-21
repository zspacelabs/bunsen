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
//! normalized. An [`OlmicroContractConfig`] builds it as an
//! [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel).
//!
//! - [`OlmicroContractConfig`]: the policy the model,
//!   [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel),
//!   is built from.
//! - [`olmoe_config`](crate::kits::language::generation::attention_lm::interop::transformers::olmoe_config):
//!   an `OLMoE`'s, Ai2's mixture of experts: the softmax-attention line's
//!   contract,
//!   [`AttentionLmContractConfig`](crate::kits::language::generation::attention_lm::AttentionLmContractConfig),
//!   read from a `config.json`, every layer full attention with a QK-norm
//!   over each projection's width
//!   ([`QkNormPlacement::Projection`](crate::blocks::transformers::attention::csa::QkNormPlacement::Projection)),
//!   rotated, and a sparse mixture of experts, under pre-norm; also an
//!   [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel).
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
//!   `allenai/olmicro/olmicro-275m-base` and
//!   `allenai/olmoe/olmoe-1b-7b-0125-instruct` the defaults, their other
//!   branches as revisions, and the factories that load one.
//! - [`interop`]: its checkpoints' ecosystem, [`interop::transformers`]: a
//!   `transformers` Olmicro's `config.json` and state-dict names, its separate
//!   query, key and value projections and convolutions joined at load.
//!
//! A tokenizer is not part of the kit; the searches are
//! [`kits::support::decoding`](crate::kits::support::decoding)'s.

mod olmicro_contract;

pub mod interop;

pub mod pretrained;
pub use olmicro_contract::*;
#[cfg(feature = "store")]
pub use pretrained::{
    OlmoConstruct,
    TOKENIZER,
    TOKENIZER_CONFIG,
};

#[cfg(all(test, feature = "store"))]
mod olmicro_toy_tests;
#[cfg(all(test, feature = "store"))]
mod olmoe_toy_tests;
