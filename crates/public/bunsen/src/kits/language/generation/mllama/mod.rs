//! # Mllama: Llama 3.2 Vision
//!
//! Meta's Llama 3.2 Vision (`transformers`' `MllamaForConditionalGeneration`):
//! a `ViT` over an image's tiles, whose tokens a Llama 3.1 decoder attends to
//! through gated cross-attention layers interleaved with its own.
//!
//! - [`blocks`]: the vision encoder, [`MllamaVisionModel`](blocks::MllamaVisionModel),
//!   built from a [`MllamaVisionConfig`](blocks::MllamaVisionConfig): each tile
//!   cut into 14-pixel patches with a class token, gated tile and position
//!   embeddings, local layers over all of an image's tiles' tokens, then gated
//!   global ones (each layer a
//!   [`CausalDecoderBlock`](crate::blocks::transformers::decoders::causal::CausalDecoderBlock)
//!   with a [`tanh_gate`](crate::blocks::transformers::decoders::causal::CausalDecoderBlockConfig::tanh_gate)
//!   in the global layers).
//! - [`processor`]: its inputs: the image processor's tiles
//!   ([`MllamaImageProcessorConfig`](processor::MllamaImageProcessorConfig),
//!   feature `images` for the pixels) and the cross-attention mask over a
//!   prompt's image tokens.
//! - [`interop`]: its checkpoints' ecosystems: [`interop::transformers`], a
//!   `MllamaForConditionalGeneration`'s `config.json` and state-dict names, and
//!   loading it (feature `store`).
//! - [`decode`]: cached decoding,
//!   [`MllamaDecodeState`](decode::MllamaDecodeState): the images set once
//!   ([`Mllama::set_images`](blocks::Mllama::set_images)), a prompt prefilled,
//!   then a token at a time, as a
//!   [`CachedLm`](crate::kits::language::generation::driver::CachedLm), and so,
//!   loaded, a [`DynCachedLm`](crate::kits::language::generation::driver::DynCachedLm):
//!   the [`Mllama`](blocks::Mllama) is its text decoder's
//!   [`LmDecoderMeta`](crate::blocks::transformers::models::language_decoder::LmDecoderMeta)
//!   and [`LmDecoderOps`](crate::blocks::transformers::models::language_decoder::LmDecoderOps).
//! - [`pretrained`] (features `store` and `cache`): the named checkpoints,
//!   Llama 3.2 11B Vision and its Instruct model (the default), and the factory
//!   that loads one into an [`MllamaConstruct`]; an entry of the language model
//!   kits' table
//!   ([`lm_kit_factories`](crate::kits::language::generation::pretrained::lm_kit_factories)),
//!   for `MllamaForConditionalGeneration`.

pub mod blocks;
pub mod decode;
pub mod interop;
pub mod pretrained;
pub mod processor;

#[cfg(feature = "store")]
pub use pretrained::MllamaConstruct;

#[cfg(all(test, feature = "store"))]
mod toy_tests;
