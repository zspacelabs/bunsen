//! # The attention language models' interop: their checkpoints' ecosystems
//!
//! - [`transformers`]: a `LlamaForCausalLM`, `Qwen3ForCausalLM`,
//!   `Qwen3MoeForCausalLM` or `OlmoeForCausalLM` checkpoint, its `config.json`
//!   and its state-dict names.

pub mod transformers;
