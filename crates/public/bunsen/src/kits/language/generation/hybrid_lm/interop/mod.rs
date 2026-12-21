//! # The hybrid language models' interop: their checkpoints' ecosystems
//!
//! - [`transformers`]: a `Qwen3_5ForConditionalGeneration`,
//!   `Qwen3_5ForCausalLM` or Qwen3.5-MoE checkpoint, or an `OlmicroForCausalLM`
//!   one (the remote code its repos carry), its `config.json` and its
//!   state-dict names.

pub mod transformers;
