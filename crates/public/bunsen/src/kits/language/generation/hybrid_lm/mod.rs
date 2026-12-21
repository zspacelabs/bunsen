//! # Hybrid language models
//!
//! The hybrid linear/full-attention decoder line: decoder-only language
//! models whose layers are mostly linear attention, a
//! [`GatedDeltaNet`](crate::blocks::transformers::mixers::GatedDeltaNet), and
//! some full attention, gated grouped-query causal self-attention with a
//! per-head QK-norm; each layer then a `SwiGLU` or a sparse mixture of
//! experts, each sublayer after an RMS norm. One contract,
//! [`HybridLmContractConfig`], builds them all as a hybrid
//! [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel),
//! out of the shared
//! [`GatedDeltaNet`](crate::blocks::transformers::mixers::GatedDeltaNet),
//! [`CausalSelfAttention`](crate::blocks::transformers::attention::csa::CausalSelfAttention),
//! [`BunsenGatedMlp`](crate::blocks::mlp::BunsenGatedMlp),
//! [`SparseMoe`](crate::blocks::transformers::moe::sparse::SparseMoe) and
//! [`RotaryEmbedding`](crate::blocks::transformers::embedding::RotaryEmbedding).
//!
//! Its defaults are `transformers`' `Qwen3_5TextConfig`'s, the line's base.
//! What varies along the line is the contract's policy:
//!
//! - which layers are full
//!   ([`layer_kinds`](HybridLmContractConfig::layer_kinds));
//! - the full attention's output gate
//!   ([`attn_output_gate`](HybridLmContractConfig::attn_output_gate)): per
//!   output value from the query projection (`Qwen3_5TextConfig`), or per
//!   output channel from a projection of its own (`OlmicroConfig`);
//! - its positions
//!   ([`partial_rotary_factor`](HybridLmContractConfig::partial_rotary_factor)):
//!   a rotary embedding over a share of each head (`Qwen3_5TextConfig`), or
//!   none (`NoPE`, `OlmicroConfig`);
//! - the `DeltaNet`'s write strength
//!   ([`beta_scale`](HybridLmContractConfig::beta_scale)) and its gated norm's
//!   epsilon ([`linear_norm_eps`](HybridLmContractConfig::linear_norm_eps));
//! - the embedding's scale and norm
//!   ([`embed_scale`](HybridLmContractConfig::embed_scale),
//!   [`embed_norm_eps`](HybridLmContractConfig::embed_norm_eps)), and a norm
//!   after every sublayer too
//!   ([`post_norms`](HybridLmContractConfig::post_norms), peri-norm), as
//!   `OlmicroConfig` has them;
//! - the experts ([`moe`](HybridLmContractConfig::moe),
//!   `Qwen3_5MoeTextConfig`), the norm epsilons, how a checkpoint stores the
//!   norms' gains
//!   ([`zero_centered_norms`](HybridLmContractConfig::zero_centered_norms)),
//!   and whether the head is the embedding.
//!
//! Decoding: the model, with its linear-attention layers, is a
//! [`StackedLm`](crate::kits::support::decoding::StackedLm), its decode state
//! its stack's
//! [`DecoderStackCache`](crate::blocks::transformers::decoders::stack::DecoderStackCache):
//! a KV cache for the full-attention layers, and a
//! [`DeltaNetState`](crate::ops::transformers::linear_attention::DeltaNetState)
//! for each linear one.
//!
//! - [`interop`]: its checkpoints' ecosystems: [`interop::transformers`], a
//!   reader per upstream layout (Qwen3.5 and its mixture of experts, Olmicro)
//!   of a `config.json` into the contract, and each layout's state-dict names.
//! - [`HybridLmConstruct`]: a model with the positions it was trained on and
//!   its checkpoint's tokenizer, generation and template files, unread.
//! - [`pretrained`] (features `store` and `cache`): the named checkpoints, one
//!   index per upstream layout (Qwen3.5's text models, dense and mixtures of
//!   experts; the Olmicro base models, their training checkpoints as
//!   revisions), each with its default, and the factories that load one.
//!
//! A tokenizer and a chat template are not part of the kit; the searches are
//! [`kits::support::decoding`](crate::kits::support::decoding)'s.

mod contract;

pub mod interop;
pub mod pretrained;

pub use contract::*;
#[cfg(feature = "store")]
pub use pretrained::{
    CHAT_TEMPLATE,
    GENERATION_CONFIG,
    HybridLmConstruct,
    TOKENIZER,
    TOKENIZER_CONFIG,
};

#[cfg(all(test, feature = "store"))]
mod olmicro_toy_tests;
#[cfg(all(test, feature = "store"))]
mod qwen3_5_toy_tests;
