//! # Qwen3 in `transformers`' names
//!
//! A `Qwen3ForCausalLM` checkpoint as bunsen's [`LmDecoderModel`]:
//!
//! - **Config:** [`qwen3_config`] (a `config.json` section, or the
//!   `text_config` of a model a Qwen3 is the text model of), and
//!   [`qwen3_config_from_str`] / [`qwen3_config_from_path`] for a whole file.
//! - **Names:** [`qwen3_rekey`], the whole state dict's, over the Llama line's
//!   layers ([`llama_layer_rekey`](crate::kits::support::transformers::interop::llama_layer_rekey)),
//!   which the kits whose text model is a Qwen3 mount.
//! - **Loading** (feature `store`): [`load_qwen3_tensors`].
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
