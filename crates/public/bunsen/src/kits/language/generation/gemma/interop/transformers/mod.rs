//! # Gemma in `transformers`' names
//!
//! A `transformers` Gemma checkpoint (Gemma 1, 2 or 3; a causal LM's, or a
//! multimodal Gemma 3's text model, its vision tower dropped) as bunsen's
//! [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel):
//!
//! - **Config:** [`gemma_config`] of a parsed `config.json`, and
//!   [`gemma_config_from_str`] / [`gemma_config_from_path`].
//! - **Names:** [`gemma_rekey`], its layers by [`gemma_layer_rekey`].
//! - **Loading** (feature `store`): the kit's construct config's
//!   [`TransformersLmKit`](crate::kits::support::pretrained::TransformersLmKit)
//!   ([`GemmaConstructConfig`](crate::kits::language::generation::gemma::pretrained::GemmaConstructConfig)),
//!   under [`gemma_rekey`].

mod config;
mod rekey;

pub use config::*;
pub use rekey::*;

#[cfg(test)]
mod tests;
