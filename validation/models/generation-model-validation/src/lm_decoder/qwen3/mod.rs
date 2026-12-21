//! # Qwen3 cross-check against pretrained references.
//!
//! Validates [`bunsen`]'s Qwen3 (`kits::language::generation::attention_lm`)
//! against an independent implementation, generated from
//! `onnx-community/Qwen3-0.6B-ONNX` (an export of `Qwen/Qwen3-0.6B`) by
//! `burn_onnx::ModelGen`, and against `transformers`' own greedy decodes of the
//! 0.6B, 1.7B, 4B and 4B-Instruct-2507 checkpoints in float32, and of the 8B in
//! bf16 (on `--features cuda`, which runs bunsen in bf16 too: in float32 the 8B
//! does not fit a 24 GB device). Every comparison runs bunsen through its
//! [`KVCache`](bunsen::ops::transformers::attention::KVCache), under each
//! [`KVCacheStorage`].
//!
//! ## This family hosts nothing, and generates nothing
//!
//! The checkpoints come through bunsen's own pinned rows, fetched at run time
//! into the weights cache by the tests that read them (feature
//! **`checkpoints`**). The generated reference comes from `bind-qwen3-onnx`'s
//! `onnx_gen`, fetched and generated at build time (feature **`reference`**).
//! Both are off by default, so a plain `cargo test` here reaches no network
//! and runs the fixture-integrity checks alone.
//!
//! `cargo validate` (`validation/tools/validate`) runs this family under a
//! profile, which chooses the models (`validation/models.yml`). Every test of a
//! model has the model's id in its path (`greedy::qwen3_1_7b`,
//! `cross::qwen3_0_6b::tracks_the_reference`), which is how a profile's
//! filter keeps or drops it:
//!
//! ```sh
//! cd validation && cargo validate run --profile medium-core --select generation::lm_decoder::qwen3
//! ```
//!
//! `gpu-tests` compiles the tests that run a model on a backend, and a
//! backend feature says which.
//!
//! ## The reference is itself checked
//!
//! The export uses onnxruntime-only ops that `burn-onnx` cannot import, so
//! `bind-qwen3-onnx` rewrites them to standard ONNX first.
//! `testdata/lm_decoder/qwen3/onnx_reference.json` records what onnxruntime
//! computes for the *published* graph on fixed ids,
//! `testdata/lm_decoder/qwen3/transformers.json` what `transformers` decodes,
//! and `testdata/lm_decoder/qwen3/transformers_bf16.json` what it decodes in
//! bf16 (`validation/tools/gen_qwen3_fixtures.py` writes all three). `testdata/
//! lm_decoder/qwen3/transformers_long.json` records its greedy decodes in
//! float32 and in bf16 at the end of a long (2263-position) multi-turn
//! conversation: the oracle bunsen's bf16 runs are measured against
//! (`gen_qwen3_fixtures.py --long`). `testdata/lm_decoder/qwen3/chat.json`
//! records `transformers`' tokenizer and chat template on fixed texts and
//! conversations (`validation/tools/gen_qwen3_chat_fixtures.py`), which
//! `bunsen_tool::language::chat`'s are held to, and
//! `testdata/lm_decoder/qwen3/chat_replies.json` its greedy replies to
//! multi-turn conversations, which `bunsen_tool::language::chat`'s sessions are
//! held to. The generated model is held to the first, so neither a defect in
//! the rewrite nor one in the ONNX import can pass for a defect in bunsen.
//!
//! `testdata/lm_decoder/qwen3/transformers_smoke.json` records `transformers`'
//! short greedy decode of `Qwen3-30B-A3B`, a mixture of experts too large for a
//! device, in float32 on the CPU (`gen_qwen3_fixtures.py --smoke`; 213 GB of
//! RAM at its peak), which bunsen's `smoke::` check holds it to on the CPU.

#![cfg_attr(not(feature = "checkpoints"), allow(unused))]

/// The family's rows, fixtures and loaders, shared by its checks.
#[macro_use]
mod support;

pub use support::*;

#[cfg(feature = "qwen3-reference")]
mod reference_decode;

#[cfg(feature = "qwen3-reference")]
pub use reference_decode::*;

/// The generated model against onnxruntime's run of the published graph.
#[cfg(all(test, feature = "qwen3-reference", feature = "gpu-tests"))]
mod reference_tests;

/// bunsen's `Qwen3-0.6B` against onnxruntime, and against the generated
/// model over a long decode.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod cross;

/// `bunsen_tool::language::chat`'s tokenizer and chat template against
/// `transformers`'. Fetches each row's tokenizer files alone; loads no model.
#[cfg(all(test, feature = "checkpoints"))]
mod chat;

/// Each hybrid row's default `thinking-mode` preset against its chat
/// template's own default. Fetches each row's `tokenizer_config.json` alone.
#[cfg(all(test, feature = "checkpoints"))]
mod template_fidelity;

/// `bunsen_tool::language::chat`'s sessions against `transformers`' greedy chat
/// replies.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod chat_session;

/// bunsen's greedy decodes against `transformers`', for every row.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod greedy;

/// bunsen's float32 decodes at the end of the long conversation against
/// `transformers`', for [`LONG_F32_ROWS`].
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod long;

/// The mixtures of experts too large for a device, on the CPU in float32:
/// each [`SMOKE_ROWS`] row's whole checkpoint loaded (`load::`), and a short
/// greedy decode against `transformers`' (`smoke::`).
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod large;

/// The mixtures of experts too large for this machine's memory, checked from
/// their checkpoints' headers alone (`header::`), on the CPU.
#[cfg(all(test, feature = "checkpoints"))]
mod headers;
