//! # Llama in `transformers`' names
//!
//! A `LlamaForCausalLM` checkpoint as bunsen's [`LmDecoderModel`]:
//!
//! - **Config:** [`llama_config`] (a `config.json`, or a section of one),
//!   [`llama_config_section`] (a Llama-line section of another `model_type`,
//!   Mllama's text model's), and [`llama_config_from_str`] /
//!   [`llama_config_from_path`] for a whole file.
//! - **Names:** the Llama line's whole state dict
//!   ([`causal_lm_rekey`](crate::kits::support::transformers::interop::causal_lm_rekey)
//!   over [`llama_layer_rekey`](crate::kits::support::transformers::interop::llama_layer_rekey)),
//!   the kit's rekey rung.
//! - **Loading** (feature `store`): the kit's construct config's
//!   [`TransformersLmKit`](crate::kits::support::pretrained::TransformersLmKit)
//!   ([`LlamaConstructConfig`](crate::kits::language::generation::llama::pretrained::LlamaConstructConfig)).
//!
//! [`LmDecoderModel`]: crate::blocks::transformers::models::language_decoder::LmDecoderModel

mod config;

pub use config::*;

#[cfg(test)]
mod tests;
