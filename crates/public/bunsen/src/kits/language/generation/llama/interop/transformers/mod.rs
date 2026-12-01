//! # Llama in `transformers`' names
//!
//! A `LlamaForCausalLM` checkpoint as bunsen's [`LmDecoderModel`]:
//!
//! - **Config:** [`llama_config`] (a `config.json`, or a section of one), and
//!   [`llama_config_from_str`] / [`llama_config_from_path`] for a whole file.
//! - **Names:** [`llama_rekey`], the state dict's.
//! - **Loading** (feature `store`): [`load_llama_tensors`].
//!
//! [`LmDecoderModel`]: crate::blocks::transformers::models::language_decoder::LmDecoderModel

#[cfg(feature = "store")]
mod weights;
#[cfg(feature = "store")]
pub use weights::*;

mod config;
mod rekey;

pub use config::*;
pub use rekey::*;

#[cfg(test)]
mod tests;
