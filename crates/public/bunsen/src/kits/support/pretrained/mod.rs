//! # The shared pretrained tier: what the kits' `pretrained` modules share
//!
//! A kit's `pretrained` holds its catalog facts and builds its construct,
//! through its `interop`'s loaders; what more than one kit's does alike is
//! here.
//!
//! - [`catalog_contracts`]: each kit's build-catalog contract, the signature
//!   its loader implements, gathered for the catalog builder.
//! - [`Probe`]s: what a pretrained's files say of its presets' values
//!   (`generation_config`, `tokenizer_config`, `chat_template`:
//!   [`builtin_probes`]), each reading its file through
//!   [`transformers::interop`](super::transformers::interop)'s mirrors. What
//!   they find accumulates ([`accumulate_probed`]). The catalog builder (`cargo
//!   catalog`) runs them when it builds the built-in catalog, and
//!   [`probe_loaded`] runs them over a checkpoint no catalog build describes.
//! - `catalog_build` (feature `catalog-build`): a catalog layer built from its
//!   source, each build's repo pinned and these probes run, as the catalog
//!   builder builds the built-in catalog.
//! - [`TransformersLmKit`]: the construct hook of a language model whose
//!   pretrained is a `transformers` checkpoint (Llama, Qwen3, Qwen3.5, Gemma,
//!   `OLMo`, Mllama): the resource-set check, the kit's interop rungs, the
//!   probed presets, and the [`LmConstruct`](super::construct::LmConstruct)
//!   they build. [`TransformersLmDecoderKit`] is the narrower rungs of a kit
//!   whose model is an
//!   [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel):
//!   its config conversion, its rekey and its probes. Such a kit's providers
//!   and factory are [`default_lm_providers`] and [`default_lm_factory`] over
//!   its catalog contract and default row.

#[cfg(feature = "catalog-build")]
pub mod catalog_build;
pub mod catalog_contracts;
mod kinds;
mod probes;
/// Audits a kit's factory and its rows: the shapes every kit's provider
/// tests share; and a `transformers` language-model kit's toy harness
/// ([`LmToy::load`](crate::blocks::transformers::models::language_decoder::testing::LmToy::load),
/// [`assert_lm_toys`](testing::assert_lm_toys)).
///
/// This module exists with the `testing` feature, and in bunsen's own unit
/// tests.
#[cfg(all(any(test, feature = "testing"), feature = "store"))]
pub mod testing;
mod transformers_lm;

pub use kinds::*;
pub use probes::*;
pub use transformers_lm::*;
