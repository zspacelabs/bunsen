//! # Qwen3 in `transformers`' names
//!
//! A `Qwen3ForCausalLM` checkpoint as bunsen's [`LmDecoderModel`]:
//!
//! - **Config:** [`qwen3_config`] (a `config.json` section, or the
//!   `text_config` of a model a Qwen3 is the text model of), and
//!   [`qwen3_config_from_str`] / [`qwen3_config_from_path`] for a whole file.
//! - **Names:** the Llama line's whole state dict
//!   ([`causal_lm_rekey`](crate::kits::support::transformers::interop::causal_lm_rekey)
//!   over [`llama_layer_rekey`](crate::kits::support::transformers::interop::llama_layer_rekey),
//!   which the kits whose text model is a Qwen3 mount), the kit's rekey rung.
//! - **Loading** (feature `store`): the kit's construct config's
//!   [`TransformersLmKit`](crate::kits::support::pretrained::TransformersLmKit)
//!   ([`Qwen3ConstructConfig`](crate::kits::language::generation::qwen3::pretrained::Qwen3ConstructConfig)).
//!
//! [`LmDecoderModel`]: crate::blocks::transformers::models::language_decoder::LmDecoderModel

mod config;

pub use config::*;

#[cfg(test)]
mod tests;
