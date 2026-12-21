//! # The hybrid language models in `transformers`' names
//!
//! A `transformers` checkpoint of the hybrid linear/full-attention line as
//! bunsen's [`LmDecoderModel`], one reader and one rekey per upstream
//! `model_type`, each reader giving a
//! [`HybridLmContractConfig`](crate::kits::language::generation::hybrid_lm::HybridLmContractConfig)
//! with that layout's policy stated:
//!
//! - **Qwen3.5**, dense or a mixture of experts (a
//!   `Qwen3_5ForConditionalGeneration`'s text model, its vision tower and
//!   multi-token-prediction head dropped, or a bare `Qwen3_5ForCausalLM`):
//!   [`qwen3_5_config`] of a parsed `config.json`, and
//!   [`qwen3_5_config_from_str`] / [`qwen3_5_config_from_path`]; its names by
//!   [`qwen3_5_rekey`] (under either of [`QWEN3_5_TEXT_PREFIXES`]), its layers
//!   by [`qwen3_5_layer_rekey`].
//! - **Olmicro** (`OlmicroForCausalLM`, the remote code its repos carry):
//!   [`olmicro_config`] of a parsed `config.json`, and
//!   [`olmicro_config_from_str`] / [`olmicro_config_from_path`], its layer
//!   kinds by [`olmicro_default_layer_kinds`] when the file states none; its
//!   names by [`olmicro_rekey`], its layers by [`olmicro_layer_rekey`].
//! - **Loading** (feature `store`): each layout's construct config's
//!   [`TransformersLmKit`](crate::kits::support::pretrained::TransformersLmKit)
//!   ([`Qwen3_5ConstructConfig`](crate::kits::language::generation::hybrid_lm::pretrained::Qwen3_5ConstructConfig),
//!   [`OlmicroConstructConfig`](crate::kits::language::generation::hybrid_lm::pretrained::OlmicroConstructConfig)),
//!   which loads and checks a checkpoint under that layout's rekey.
//!
//! [`LmDecoderModel`]: crate::blocks::transformers::models::language_decoder::LmDecoderModel

mod olmicro;
mod olmicro_rekey;
mod qwen3_5;
mod qwen3_5_rekey;

pub use olmicro::*;
pub use olmicro_rekey::*;
pub use qwen3_5::*;
pub use qwen3_5_rekey::*;

#[cfg(test)]
mod olmicro_tests;
#[cfg(test)]
mod qwen3_5_tests;
