//! # The attention language models in `transformers`' names
//!
//! A `transformers` checkpoint of the softmax-attention line as bunsen's
//! [`LmDecoderModel`], one reader per upstream `model_type`, each giving an
//! [`AttentionLmContractConfig`](crate::kits::language::generation::attention_lm::AttentionLmContractConfig)
//! with that layout's policy stated:
//!
//! - **Llama** (`LlamaForCausalLM`): [`llama_config`] (a `config.json`),
//!   [`llama_config_section`] (a Llama-line section of another `model_type`,
//!   Mllama's text model's), and [`llama_config_from_str`] /
//!   [`llama_config_from_path`] for a whole file.
//! - **Qwen3** (`Qwen3ForCausalLM`, `Qwen3MoeForCausalLM`): [`qwen3_config`] (a
//!   `config.json` section, or the `text_config` of a model a Qwen3 is the text
//!   model of), and [`qwen3_config_from_str`] / [`qwen3_config_from_path`] for
//!   a whole file.
//! - **`OLMoE`** (`OlmoeForCausalLM`): [`olmoe_config`] of a parsed
//!   `config.json`, and [`olmoe_config_from_str`] / [`olmoe_config_from_path`].
//! - **Names:** each layout's whole state dict is the Llama line's
//!   ([`causal_lm_rekey`](crate::kits::support::transformers::interop::causal_lm_rekey)
//!   over [`llama_layer_rekey`](crate::kits::support::transformers::interop::llama_layer_rekey)),
//!   a mixture's experts stacked at load.
//! - **Loading** (feature `store`): each layout's construct config's
//!   [`TransformersLmKit`](crate::kits::support::pretrained::TransformersLmKit)
//!   ([`LlamaConstructConfig`](crate::kits::language::generation::attention_lm::pretrained::LlamaConstructConfig),
//!   [`Qwen3ConstructConfig`](crate::kits::language::generation::attention_lm::pretrained::Qwen3ConstructConfig),
//!   [`OlmoeConstructConfig`](crate::kits::language::generation::attention_lm::pretrained::OlmoeConstructConfig)).
//!
//! [`LmDecoderModel`]: crate::blocks::transformers::models::language_decoder::LmDecoderModel

mod llama;
mod olmoe;
mod qwen3;

pub use llama::*;
pub use olmoe::*;
pub use qwen3::*;

#[cfg(test)]
mod llama_tests;
#[cfg(test)]
mod olmoe_tests;
#[cfg(test)]
mod qwen3_tests;
