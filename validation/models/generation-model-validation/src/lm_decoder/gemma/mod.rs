//! # Gemma cross-check against `transformers`.
//!
//! Validates [`bunsen`]'s Gemma (`kits::language::generation::gemma`) against
//! `transformers`' own greedy decodes, in float32, of `gemma-3-270m`,
//! `gemma-3-1b-pt`, `gemma-3-4b-pt` (its text model, run through
//! `Gemma3ForConditionalGeneration`; the smallest Gemma 3 with the linearly
//! scaled global table), `gemma-2-2b` (Gemma 2's caps and alternating
//! layers, stored in float32) and the instruction-tuned `gemma-3-1b-it` and
//! `gemma-2-2b-it`, and in bf16 of `gemma-2-9b` (on `--features
//! cuda`, which runs bunsen in bf16 too: in float32 it does not fit a 24 GB
//! device). Every comparison runs bunsen through its
//! [`KVCache`](bunsen::ops::transformers::attention::KVCache), under each
//! [`KVCacheStorage`]; the window checks run past each row's sliding window,
//! where a sliding layer's cache keeps only its window. The
//! instruction-tuned rows also hold `bunsen_tool::language::chat`'s sessions to
//! `transformers`' greedy replies, turn by turn, and bunsen's decodes at the
//! end of a long conversation to `transformers`', in float32 and in bf16 (the
//! bf16 ones on `--features cuda`, `gemma-2-9b-it` among them).
//!
//! ## This family hosts nothing
//!
//! The checkpoints come through bunsen's own pinned rows on the `unsloth/`
//! mirrors, fetched at run time into the weights cache by the tests that
//! read them (feature **`checkpoints`**), which is off by default. No
//! Gemma file is committed: the fixtures are ids, texts and logits
//! (`validation/tools/gen_gemma_fixtures.py` writes them):
//!
//! - `testdata/lm_decoder/gemma/transformers.json`: the float32 greedy decodes,
//!   of [`ROWS`];
//! - `testdata/lm_decoder/gemma/transformers_window.json`: the float32 decodes
//!   after a prompt longer than the row's window;
//! - `testdata/lm_decoder/gemma/transformers_bf16.json`: `gemma-2-9b`'s bf16
//!   decode, and how far `transformers`' own bf16 prefill logits are from its
//!   float32 ones;
//! - `testdata/lm_decoder/gemma/chat.json`: the tokenizer and chat template of
//!   `gemma-3-1b-it` and `gemma-2-2b-it` on fixed texts and conversations;
//! - `testdata/lm_decoder/gemma/chat_replies.json`: their greedy replies in
//!   multi-turn sessions;
//! - `testdata/lm_decoder/gemma/transformers_long.json`: a long conversation,
//!   and the float32 and bf16 decodes at its end of each of [`LONG_ROWS`].
//!
//! `cargo validate` (`validation/tools/validate`) runs this family under a
//! profile (`validation/models.yml`). Every test of a model has the model's
//! id in its path (`greedy::gemma_3_270m`), which is how a profile's filter
//! keeps or drops it:
//!
//! ```sh
//! cd validation && cargo validate run --profile small-core --select generation::lm_decoder::gemma
//! ```

#![cfg_attr(not(feature = "checkpoints"), allow(unused))]

/// The family's rows, fixtures and loaders, shared by its checks.
#[macro_use]
mod support;

pub use support::*;

/// Each row's checkpoint `config.json`. Fetches the configs alone.
#[cfg(all(test, feature = "checkpoints"))]
mod configs;

/// `bunsen_tool::language::chat`'s tokenizer and chat template against
/// `transformers`'. Fetches each row's tokenizer files alone.
#[cfg(all(test, feature = "checkpoints"))]
mod chat;

/// bunsen's float32 greedy decodes against `transformers`', for every row.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod greedy;

/// bunsen's float32 decodes past each row's sliding window against
/// `transformers`'.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod window;

/// `bunsen_tool::language::chat`'s sessions against `transformers`' greedy
/// replies.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod chat_session;

/// bunsen's float32 decodes at the end of a long conversation against
/// `transformers`'.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod long;
