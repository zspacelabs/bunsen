//! # The `OLMo` family in `transformers`' names
//!
//! A `transformers` Olmicro checkpoint (`OlmicroForCausalLM`, the remote
//! code its repos carry) as bunsen's
//! [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel):
//!
//! - **Config:** [`olmicro_config`] of a parsed `config.json`, and
//!   [`olmicro_config_from_str`] / [`olmicro_config_from_path`].
//! - **Names:** [`olmicro_rekey`], its layers by [`olmicro_layer_rekey`].
//! - **Loading** (feature `store`): `load_olmicro_tensors`; with `cache`,
//!   `load_olmicro`, a resource set's checkpoint.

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
