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
//!   `OLMoE`'s, the Llama line's whole state dict
//!   ([`causal_lm_rekey`](crate::kits::support::transformers::interop::causal_lm_rekey)
//!   over [`llama_layer_rekey`](crate::kits::support::transformers::interop::llama_layer_rekey)),
//!   the experts stacked.
//! - **Loading** (feature `store`): the construct configs'
//!   [`TransformersLmKit`](crate::kits::support::pretrained::TransformersLmKit)
//!   ([`OlmicroConstructConfig`](crate::kits::language::generation::olmo::pretrained::OlmicroConstructConfig),
//!   [`OlmoeConstructConfig`](crate::kits::language::generation::olmo::pretrained::OlmoeConstructConfig)),
//!   which load and check a checkpoint under them.

mod config;
mod rekey;

pub use config::*;
pub use rekey::*;

#[cfg(test)]
mod tests;
