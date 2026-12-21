//! # Qwen3.5 cross-check against `transformers`.
//!
//! Validates [`bunsen`]'s dense Qwen3.5
//! (`kits::language::generation::hybrid_lm`) against `transformers`' own greedy
//! decodes, in float32, of `qwen3.5-0.8b` (equal linear key and value heads, a
//! tied head), `qwen3.5-2b` (wider) and `qwen3.5-4b` (twice the value heads),
//! and in bf16 of `qwen3.5-9b` (on `--features cuda`, which runs bunsen in bf16
//! too: in float32 it does not fit a 24 GB device; its head is its own). Every
//! comparison runs bunsen through its decode state, a KV cache for the
//! full-attention layers under each [`KVCacheStorage`] and a state for each
//! linear one: a prefill, which runs the delta rule a chunk at a time, then one
//! step per token. The chunk checks run a prompt of several chunks first.
//!
//! ## This family hosts nothing
//!
//! The checkpoints come through bunsen's own pinned rows, fetched at run time
//! into the weights cache by the tests that read them (feature
//! **`checkpoints`**), which is off by default. No Qwen3.5 file is committed:
//! the fixtures are ids, texts and logits
//! (`validation/tools/gen_qwen3_5_fixtures.py` writes them):
//!
//! - `testdata/lm_decoder/qwen3_5/transformers.json`: the float32 greedy
//!   decodes, of [`ROWS`];
//! - `testdata/lm_decoder/qwen3_5/transformers_chunks.json`: the float32
//!   decodes after a prompt of several of the delta rule's chunks;
//! - `testdata/lm_decoder/qwen3_5/transformers_bf16.json`: `qwen3.5-9b`'s bf16
//!   decode, and how far `transformers`' own bf16 prefill logits are from its
//!   float32 ones;
//! - `testdata/lm_decoder/qwen3_5/chat.json`: the tokenizers and chat templates
//!   of [`CHAT_ROWS`] on fixed texts and conversations
//!   (`validation/tools/gen_qwen3_5_chat_fixtures.py`);
//! - `testdata/lm_decoder/qwen3_5/chat_replies.json`: `qwen3.5-0.8b`'s greedy
//!   replies in multi-turn sessions, which `bunsen_tool::language::chat`'s
//!   sessions are held to.
//!
//! `cargo validate` (`validation/tools/validate`) runs this family under a
//! profile (`validation/models.yml`). Every test of a model has the model's
//! id in its path (`greedy::qwen3_5_0_8b`), which is how a profile's filter
//! keeps or drops it:
//!
//! ```sh
//! cd validation && cargo validate run --profile medium-core --select generation::lm_decoder::qwen3_5
//! ```

#![cfg_attr(not(feature = "checkpoints"), allow(unused))]

/// The family's rows, fixtures and loaders, shared by its checks.
#[macro_use]
mod support;

pub use support::*;

/// Each row's checkpoint `config.json`, read with Qwen3.5's policy. Fetches
/// the configs alone.
#[cfg(all(test, feature = "checkpoints"))]
mod configs;

/// `bunsen_tool::language::chat`'s tokenizer and chat template against
/// `transformers`'. Fetches each row's tokenizer files alone.
#[cfg(all(test, feature = "checkpoints"))]
mod chat;

/// `bunsen_tool::language::chat`'s sessions against `transformers`' greedy
/// replies.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod chat_session;

/// bunsen's float32 greedy decodes against `transformers`', for every row.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod greedy;

/// bunsen's float32 decodes after a prompt of several chunks against
/// `transformers`'.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod chunks;

/// The mixtures of experts no device holds whole, by their first layers
/// alone, against `transformers`'.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod slice;

/// The mixtures of experts too large for this machine's memory, checked from
/// their checkpoints' headers alone (`header::`), on the CPU.
#[cfg(all(test, feature = "checkpoints"))]
mod headers;
