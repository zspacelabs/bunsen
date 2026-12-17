//! # ZONOS3-Mini cross-check against Zyphra's reference.
//!
//! Validates [`bunsen`]'s ZONOS3-Mini (`kits::speech::tts::zonos3`) against
//! upstream's reference implementation over the pretrained checkpoint
//! (`Zyphra/ZONOS3-Mini-hf`, bunsen's row [`MODEL`]):
//!
//! - its tokenizer's ids for the UDHR texts, and the prompt rows it lays out
//!   for each of upstream's own prompt requests ([`fixtures::REQUESTS`]), from
//!   their normalized text (`prompts`, on the CPU, without the weights);
//! - its language model's logits in float32, over the reference's prompts: the
//!   prefill, then [`fixtures::STEPS`] decode steps teacher-forced through its
//!   cache (`logits`);
//! - its codec's audio from fixed codes, in float32 (`codec`);
//! - its speaker encoder over each stock voice's codec render, from the clip at
//!   44.1 kHz to the embedding, in float32 (`speaker`);
//! - a voice cloned from a clip of a speaker it does not ship, end to end
//!   (`clone`): the voice file round-trips, its speech is understood (Whisper's
//!   word error rate), and sounds like the clip rather than a stock voice (the
//!   speaker encoder's cosines);
//! - its driver, a take of a stock voice end to end (`driver`): it ends on the
//!   end of audio, at a plausible length;
//! - the logits again in bf16 on CUDA, against the reference's own bf16
//!   (`tests/cuda_bf16/zonos3/zonos3.rs`).
//!
//! ## This family hosts nothing
//!
//! The checkpoint comes through bunsen's own pinned row, fetched at run time
//! into the weights cache by the tests that read it (feature
//! **`checkpoints`**), which is off by default. No ZONOS3 file is committed:
//! the fixtures are rows, ids, logit summaries and audio summaries
//! (`validation/tools/gen_zonos3_fixtures.py` writes them; [`fixtures`]
//! reads them):
//!
//! - `testdata/zonos3/zonos3/reference.safetensors`: upstream's float32
//!   reference language model over upstream's own prompt requests, its prefill
//!   logits and teacher-forced decode steps;
//! - `testdata/zonos3/zonos3/reference_bf16.safetensors`: the same in bfloat16;
//! - `testdata/zonos3/zonos3/codec.safetensors`: the `-hf` codec's audio from
//!   fixed codes;
//! - `testdata/zonos3/zonos3/speaker.safetensors`: the `-hf` speaker encoder's
//!   stages and embedding over each stock voice's codec render;
//! - `testdata/zonos3/zonos3/tokenizer.safetensors`: the `-hf` tokenizer's ids
//!   for the UDHR texts.
//!
//! `cargo validate` (`validation/tools/validate`) runs this family under a
//! profile (`validation/models.yml`). Every test of the model has its id in
//! its path (`logits::zonos3_mini`):
//!
//! ```sh
//! cd validation && cargo validate run --profile medium-core --select tts::zonos3::zonos3
//! ```

#![cfg_attr(not(feature = "checkpoints"), allow(unused))]

/// The family's rows, fixtures and loaders, shared by its checks.
mod support;

pub use support::*;

pub mod fixtures;

#[cfg(all(test, feature = "checkpoints"))]
mod prompts;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod logits;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod codec;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod driver;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod speaker;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod clone;
