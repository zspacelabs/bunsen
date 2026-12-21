//! # `OLMoE` cross-check against `transformers`.
//!
//! Validates [`bunsen`]'s `OLMoE` (`kits::language::generation::attention_lm`,
//! its `olmoe` reader) against `transformers`' own `OlmoeForCausalLM`. The
//! checks are split by what a machine holds, the whole model being 13.8 GB
//! in bf16 and 27.7 GB in float32:
//!
//! - `olmoe-1b-7b-0924`, bf16 on disk: the whole model in bf16 on CUDA, a
//!   greedy decode (`tests/cuda_bf16/lm_decoder/olmo/olmoe.rs`); and in float32
//!   its first [`SLICE_LAYERS`] layers on a card (`slice::`), against
//!   `transformers`' hidden states there;
//! - `olmoe-1b-7b-0125`, float32 on disk: the whole model in float32 on the
//!   CPU, a greedy decode (`greedy::`), with no bf16 rounding of its weights;
//! - `olmoe-1b-7b-0125-instruct`: the whole model in bf16 on CUDA;
//! - the 0924 SFT and Instruct and the 0125 DPO: their checkpoints' headers
//!   held to the model (`header::`).
//!
//! Every decode runs bunsen through its KV cache, under each
//! [`KVCacheStorage`]: a prefill, then one step per token.
//!
//! ## This family hosts nothing
//!
//! The checkpoints come through bunsen's own pinned rows, fetched at run time
//! into the weights cache by the tests that read them (feature
//! **`checkpoints`**), which is off by default. No `OLMoE` file is committed:
//! the fixtures are ids, texts and logits
//! (`validation/tools/gen_olmoe_fixtures.py` writes them):
//!
//! - `testdata/lm_decoder/olmo/olmoe/transformers.json`: the float32 greedy
//!   decode of the 0125 base;
//! - `testdata/lm_decoder/olmo/olmoe/transformers_bf16.json`: the bf16 decodes,
//!   and how far `transformers`' own bf16 prefill logits are from its float32
//!   ones;
//! - `testdata/lm_decoder/olmo/olmoe/transformers_slice.json`: the 0924 base's
//!   first layers' output;
//! - `testdata/lm_decoder/olmo/olmoe/tokenizer.json`: texts, and the ids each
//!   release's tokenizer encodes them to;
//! - `testdata/lm_decoder/olmo/olmoe/chat.json`: conversations, as each
//!   release's chat template renders them, and their ids.
//!
//! `cargo validate` (`validation/tools/validate`) runs this family under a
//! profile (`validation/models.yml`). Every test of a model has the model's
//! id in its path (`slice::olmoe_1b_7b_0924`), which is how a profile's filter
//! keeps or drops it:
//!
//! ```sh
//! cd validation && cargo validate run --profile medium-core --select generation::lm_decoder::olmo::olmoe
//! ```

#![cfg_attr(not(feature = "checkpoints"), allow(unused))]

/// The family's rows, fixtures and loaders, shared by its checks.
#[macro_use]
mod support;

pub use support::*;

/// Every row's checkpoint `config.json`: one geometry, read with `OLMoE`'s
/// policy. Fetches the configs alone.
#[cfg(all(test, feature = "checkpoints"))]
mod configs;

/// bunsen's tokenizer against `transformers`', each release's. Fetches the
/// tokenizer files alone.
#[cfg(all(test, feature = "checkpoints"))]
mod tokenizer;

/// The rows checked from their checkpoints' headers alone.
#[cfg(all(test, feature = "checkpoints"))]
mod headers;

/// Each release's chat template, as `bunsen_tool::language::chat` renders it,
/// against `transformers`'. Fetches the tokenizer files alone.
#[cfg(all(test, feature = "checkpoints"))]
mod chat;

/// bunsen's float32 greedy decode of the 0125 base against `transformers`'.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod greedy;

/// The 0924 base's first layers in float32 against `transformers`'.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod slice;
