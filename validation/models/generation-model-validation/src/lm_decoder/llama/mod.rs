//! # Llama cross-check against `transformers`.
//!
//! Validates [`bunsen`]'s Llama (`kits::language::generation::attention_lm`)
//! against `transformers`' own greedy decodes, in float32, of `llama-3.2-1b`,
//! `llama-3.2-1b-instruct`, `llama-3.2-3b-instruct`, `llama-guard-3-1b`
//! (the untied head, and NTK-by-parts at a factor of 8 rather than 32) and
//! `llama-2-7b-chat` (multi-head, on the CPU: stored in f16, it loads in f32,
//! 27 GB); of `llama-2-13b-chat`, past a device in f32, by a `load` and a
//! short `smoke` decode on the CPU (`large::`); and
//! in bf16, on `--features cuda` (which runs bunsen in bf16 too: in float32
//! an 8B does not fit a 24 GB device), of `llama-3-8b-instruct`,
//! `llama-3.1-8b-instruct` and `llama-guard-3-8b`. Llama 3.2 Vision is
//! [`mllama`](crate::mllama::mllama)'s. Every comparison runs
//! bunsen through its
//! [`KVCache`](bunsen::ops::transformers::attention::KVCache), under each
//! [`KVCacheStorage`]. The chat rows also hold `bunsen_tool::language::chat`'s
//! tokenizer and chat template to `transformers`' (Llama 3.2's template
//! dating its system turn by `strftime_now`; Llama Guard 3 1B's reading
//! content parts and listing its categories in order; Llama 3's, 3.1's and
//! Guard 3 8B's; Llama 2's `[INST]`), and the 1B rows' sessions to
//! `transformers`' greedy replies, turn by turn.
//!
//! ## This family hosts nothing
//!
//! The checkpoints come through bunsen's own pinned rows, from Meta's gated
//! `meta-llama/` repos, fetched at run time into the weights cache by the
//! tests that read them (feature **`checkpoints`**), which is off by default;
//! the Hub token's account must have accepted each family's license. No Llama
//! file is committed here: the fixtures are ids, texts and logits
//! (`validation/tools/gen_llama_fixtures.py` writes them):
//!
//! - `testdata/lm_decoder/llama/transformers.json`: the float32 greedy decodes,
//!   of [`ROWS`];
//! - `testdata/lm_decoder/llama/transformers_smoke.json`: the short float32
//!   decodes of [`SMOKE_ROWS`];
//! - `testdata/lm_decoder/llama/transformers_bf16.json`: the bf16 greedy
//!   decodes of [`BF16_ROWS`], and how far `transformers`' own bf16 prefill
//!   logits are from its float32 ones;
//! - `testdata/lm_decoder/llama/chat.json`: the tokenizer and chat template of
//!   [`CHAT_ROWS`] on fixed texts and conversations, rendered at [`now`];
//! - `testdata/lm_decoder/llama/chat_replies.json`: the greedy replies of
//!   [`SESSION_ROWS`] in sessions.
//!
//! `cargo validate` (`validation/tools/validate`) runs this family under a
//! profile (`validation/models.yml`). Every test of a model has the model's
//! id in its path (`lm_decoder::llama::greedy::llama_3_2_1b`), which is how a
//! profile's filter keeps or drops it:
//!
//! ```sh
//! cd validation && cargo validate run --profile medium-core --select generation::lm_decoder::llama
//! ```

#![cfg_attr(not(feature = "checkpoints"), allow(unused))]

/// The family's rows, fixtures and loaders, shared by its checks.
#[macro_use]
mod support;

pub use support::*;

/// `bunsen_tool::language::chat`'s tokenizer and chat template against
/// `transformers`'. Fetches each row's tokenizer files alone.
#[cfg(all(test, feature = "checkpoints"))]
mod chat;

/// bunsen's float32 greedy decodes against `transformers`', for every row.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod greedy;

/// The rows too large for a device in float32, on the CPU: a `load` and a
/// `smoke` check.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod large;

/// `bunsen_tool::language::chat`'s sessions against `transformers`' greedy
/// replies.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod chat_session;
