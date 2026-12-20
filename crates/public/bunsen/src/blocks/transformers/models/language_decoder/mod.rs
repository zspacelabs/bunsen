//! # The language decoder
//!
//! [`LmDecoderModel`], the generic decoder-only language model: a token
//! embedding and an [`LmStackDecoder`], a
//! [`DecoderStack`](crate::blocks::transformers::decoders::stack::DecoderStack)
//! and a head, which a named model's kit wraps
//! ([`LmDecoderHolder`], [`LmDecoderWrapper`]). A model whose rows are not one
//! table's lookups holds an [`LmStackDecoder`] alone, with its own embedder
//! ([`LmStackDecoderConfig`]).
//!
//! - Configs: [`LmDecoderVariantConfig`], the stack in any of its configs'
//!   shapes, lowers to [`LmDecoderStructureConfig`], which builds the model.
//! - Decoding: through a
//!   [`DecoderStackCache`](crate::blocks::transformers::decoders::stack::DecoderStackCache),
//!   any stack; or through a flat
//!   [`KVCache`](crate::ops::transformers::attention::KVCache)
//!   ([`LmKvForwardHidden`]) when every layer attends (a stack with
//!   linear-attention layers refuses one).
//! - API, by layer: [`LmDecoderOps`] and [`LmDecoderMeta`], which say nothing
//!   of the forward (the embedding, head, rotary tables, dtype); and
//!   [`LmPlainStackOps`], for a model whose forward is its stack's alone (the
//!   stack, the attention weights), which the kinds' forwards and a
//!   stack-cached decode build on.
//! - Kits' configs: [`LmContractMeta`], what a named model's config answers
//!   beside [`LmDecoderMeta`] (the head's tying and logits dtype, the KV
//!   cache's pre-size), with the head, a plain embedding and a first-layers
//!   slice it builds alike; and [`LmSparseMoeConfig`], the mixture of experts
//!   such a config states.
//! - Holders and wrappers: a kit's model that holds exactly an
//!   [`LmDecoderModel`] implements [`LmDecoderHolder`], and gets the
//!   forward-free API and its build through blanket impls; one whose forward is
//!   the model's also implements [`LmDecoderWrapper`], and gets the forward, by
//!   its kind. It writes no pass-throughs.
//!
//! ## Discussion
//!
//! The stack-cached decode is
//! [`StackedLm`](crate::kits::support::decoding::StackedLm), which every
//! [`LmPlainStackOps`] model is by a blanket impl.

mod config;
mod contract;
mod model;
mod ops;
mod stack_decoder;
mod wrapper;

pub use config::*;
pub use contract::*;
pub use model::*;
pub use ops::*;
pub use stack_decoder::*;
pub use wrapper::*;

#[cfg(all(feature = "testing", feature = "store"))]
pub mod testing;

#[cfg(test)]
mod tests;
