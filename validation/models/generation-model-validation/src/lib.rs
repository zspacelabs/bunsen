//! # Text generation model validation
//!
//! bunsen's `kits::language::generation` kits held to independent references,
//! against `transformers`' and upstream's own decodes, chat templates and
//! sessions: by the group of the model each kit builds, then by family (the
//! kit):
//!
//! - [`lm_decoder`] (`qwen3`, `qwen3_5`, `gemma`, `llama`, `olmo`);
//! - [`mllama`] (`mllama`);
//! - [`nanochat`] (`nanochat`).
//!
//! A test's path is its group, its family, then its check and row
//! (`lm_decoder::qwen3::greedy::qwen3_0_6b`); `cargo validate run --select
//! generation::lm_decoder::qwen3` runs one family's tests
//! (`validation/README.md`).

pub mod lm_decoder;
pub mod mllama;
pub mod nanochat;
