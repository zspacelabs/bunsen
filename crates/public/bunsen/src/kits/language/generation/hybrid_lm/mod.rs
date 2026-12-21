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
//! Its defaults are `transformers`' `Qwen3_5TextConfig`'s, the line's base,
//! so each of Olmicro's extras defaults to Qwen3.5's behavior. What varies
//! along the line is the contract's policy, and each upstream layout's reader
//! ([`interop::transformers`]) states every field of it that its checkpoints
//! set:
//!
//! - which layers are full
//!   ([`layer_kinds`](HybridLmContractConfig::layer_kinds),
//!   [`full_attention_interval`](HybridLmContractConfig::full_attention_interval)):
//!   Qwen3.5's `layer_types`, else every `full_attention_interval`-th layer
//!   (every fourth when the file is silent); Olmicro's `layer_types`, else its
//!   own rule ([`olmicro_default_layer_kinds`](interop::transformers::olmicro_default_layer_kinds));
//! - the full attention's output gate
//!   ([`attn_output_gate`](HybridLmContractConfig::attn_output_gate)): per
//!   output value from the query projection for Qwen3.5 (the default), per
//!   output channel from a projection of its own for Olmicro
//!   (`use_attention_gate`);
//! - its positions
//!   ([`partial_rotary_factor`](HybridLmContractConfig::partial_rotary_factor),
//!   [`rope_theta`](HybridLmContractConfig::rope_theta),
//!   [`qk_norm_placement`](HybridLmContractConfig::qk_norm_placement)): a
//!   rotary embedding over a share of each head, the QK-norm before it, for
//!   Qwen3.5; none (`NoPE`, a factor of 0) for Olmicro, its QK-norm after the
//!   rotary embedding, which rotates nothing;
//! - the `DeltaNet`'s write strength
//!   ([`beta_scale`](HybridLmContractConfig::beta_scale)) and its gated norm's
//!   epsilon ([`linear_norm_eps`](HybridLmContractConfig::linear_norm_eps)): 1
//!   and the norm epsilon for Qwen3.5 (the defaults); 2 (with
//!   `linear_allow_neg_eigval`) and 1e-5 for Olmicro;
//! - the embedding's scale and norm
//!   ([`embed_scale`](HybridLmContractConfig::embed_scale),
//!   [`embed_norm_eps`](HybridLmContractConfig::embed_norm_eps)) and a norm
//!   after every sublayer too
//!   ([`post_norms`](HybridLmContractConfig::post_norms), peri-norm): none for
//!   Qwen3.5 (the defaults); all three for Olmicro;
//! - how a checkpoint stores the norms' gains
//!   ([`zero_centered_norms`](HybridLmContractConfig::zero_centered_norms)):
//!   zero-centered for Qwen3.5 (the default), as applied for Olmicro;
//! - the experts ([`moe`](HybridLmContractConfig::moe)): a Qwen3.5 mixture of
//!   experts' (`Qwen3_5MoeTextConfig`), with its shared expert; none otherwise;
//! - the norm epsilon ([`rms_eps`](HybridLmContractConfig::rms_eps)), the
//!   linear layers' convolution
//!   ([`linear_conv_kernel`](HybridLmContractConfig::linear_conv_kernel)) and
//!   whether the head is the embedding
//!   ([`tied_head`](HybridLmContractConfig::tied_head)): each file's.
//!
//! The rest (the rotary convention, the softmax's widening, the logits'
//! dtype, the KV cache's first allocation) is bunsen's, the same for every
//! layout.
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
