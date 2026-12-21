//! # The `OLMo` family in `transformers`' names
//!
//! A `transformers` Olmicro checkpoint (`OlmicroForCausalLM`, the remote
//! code its repos carry) as bunsen's
//! [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel):
//!
//! - **Config:** [`olmicro_config`] of a parsed `config.json`, and
//!   [`olmicro_config_from_str`] / [`olmicro_config_from_path`], its layer
//!   kinds by [`olmicro_default_layer_kinds`] when the file states none.
//! - **Names:** [`olmicro_rekey`], its layers by [`olmicro_layer_rekey`].
//! - **Loading** (feature `store`): the construct config's
//!   [`TransformersLmKit`](crate::kits::support::pretrained::TransformersLmKit)
//!   ([`OlmicroConstructConfig`](crate::kits::language::generation::olmo::pretrained::OlmicroConstructConfig)),
//!   which loads and checks a checkpoint under it.
//!
//! An `OLMoE` checkpoint's reader is the softmax-attention line's,
//! [`olmoe_config`](crate::kits::language::generation::attention_lm::interop::transformers::olmoe_config).

mod config;
mod rekey;

pub use config::*;
pub use rekey::*;

#[cfg(test)]
mod tests;
