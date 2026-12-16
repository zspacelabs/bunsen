//! # The `OLMo` family in `transformers`' names
//!
//! A `transformers` Olmicro checkpoint (`OlmicroForCausalLM`, the remote
//! code its repos carry) or `OLMoE` checkpoint (`OlmoeForCausalLM`,
//! `transformers`' own) as bunsen's
//! [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel):
//!
//! - **Config:** [`olmicro_config`] and [`olmoe_config`] of a parsed
//!   `config.json`, and their `_from_str` / `_from_path` forms.
//! - **Names:** [`olmicro_rekey`], its layers by [`olmicro_layer_rekey`];
//!   [`olmoe_rekey`], its layers by the Llama line's
//!   ([`llama_layer_rekey`](crate::kits::support::transformers::interop::llama_layer_rekey)),
//!   the experts stacked.
//! - **Loading** (feature `store`): `load_olmicro_tensors` and
//!   `load_olmoe_tensors`, and their header checks; with `cache`,
//!   `load_olmicro` and `load_olmoe`, a resource set's checkpoint.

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
