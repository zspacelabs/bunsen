//! # Qwen3-TTS cross-check against `qwen_tts`.
//!
//! Validates [`bunsen`]'s Qwen3-TTS (`kits::speech::tts::qwen3_tts`) against
//! upstream's implementation, `qwen_tts` 0.1.1, over the pretrained checkpoint
//! (`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`, bunsen's row [`MODEL`]):
//!
//! - its tokenizer, built from the repository's slow files, against the
//!   processor's ids for the test texts and each request's chat-wrapped text
//!   (`tokenizer`, without the weights);
//! - its prompt, from those ids, and the talker's and code predictor's logits
//!   in float32 over a take dictated upstream's greedy codes ([`run_forced`]),
//!   against upstream's (`logits`);
//! - its greedy take, code for code (`take`);
//! - its codec's audio from fixed codes, through upstream's chunked decode,
//!   past one chunk too (`codec`);
//! - the TTS driver over the model: a sampled take, and Harvard sentences
//!   transcribed by Whisper within a word error rate (`driver`);
//! - the logits again in bf16 on CUDA
//!   (`tests/cuda_bf16/qwen3_tts/qwen3_tts.rs`).
//!
//! ## This family hosts nothing
//!
//! The checkpoint comes through bunsen's own pinned row, fetched at run time
//! into the weights cache by the tests that read it (feature
//! **`checkpoints`**), which is off by default. No Qwen3-TTS file is
//! committed: the fixtures are ids, summaries of logits and embeddings, and
//! summaries of audio (`validation/tools/gen_qwen3_tts_fixtures.py` writes
//! them; [`fixtures`] reads them).
//!
//! `cargo validate` (`validation/tools/validate`) runs this family under a
//! profile (`validation/models.yml`). Every test of the model has its id in
//! its path (`logits::qwen3_tts_12hz_0_6b_customvoice`):
//!
//! ```sh
//! cd validation && cargo validate run --profile medium-core --select tts::qwen3_tts::qwen3_tts
//! ```

#![cfg_attr(not(feature = "checkpoints"), allow(unused))]

/// The family's rows, fixtures and loaders, shared by its checks.
mod support;

pub use support::*;

pub mod fixtures;

#[cfg(all(test, feature = "checkpoints"))]
mod tokenizer;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod logits;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod take;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod codec;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod driver;
