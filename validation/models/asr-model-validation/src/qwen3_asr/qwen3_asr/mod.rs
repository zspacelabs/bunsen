//! # Qwen3-ASR cross-check against pretrained references.
//!
//! Validates [`bunsen`]'s Qwen3-ASR implementation against an independent
//! one, generated from `OpenVoiceOS/qwen3-asr-0.6b-onnx` (an export of
//! `Qwen/Qwen3-ASR-0.6B-hf`) by `burn_onnx::ModelGen`, and against
//! `transformers`' own decode of real speech.
//!
//! ## This family hosts nothing, and generates nothing
//!
//! The checkpoints come through bunsen's own pinned rows, fetched at run time
//! into the weights cache by the tests that read them (feature
//! **`checkpoints`**). The generated reference comes from
//! `bind-qwen3-asr-onnx`'s `onnx_gen`, fetched and generated at build time
//! (feature **`reference`**). Both are off by default, so a plain `cargo
//! test` here reaches no network and runs the fixture-integrity checks alone.
//!
//! `cargo validate` (`validation/tools/validate`) runs this family under a
//! profile, which chooses the models (`validation/models.yml`). Every test of a
//! model has the model's id in its path
//! (`speech::transcribes_like_transformers::phonon_1`,
//! `staged::qwen3_asr_0_6b::audio_matches_onnxruntime`):
//!
//! ```sh
//! cd validation && cargo validate run --profile medium-core --select asr::qwen3_asr::qwen3_asr
//! ```
//!
//! `gpu-tests` compiles the tests that run a model on a backend, and a
//! backend feature says which.
//!
//! ## The reference is itself checked
//!
//! `testdata/qwen3_asr/qwen3_asr/onnx_reference.json` records what onnxruntime,
//! the export's own runtime, computes for each graph on deterministic synthetic
//! input, and `testdata/qwen3_asr/qwen3_asr/jfk_moon.json` what `transformers`
//! decodes for real speech (`validation/tools/gen_qwen3_asr_fixtures.py` writes
//! both). The generated models are held to the first, so a defect in the ONNX
//! import cannot pass for a defect in bunsen.

#![cfg_attr(not(feature = "checkpoints"), allow(unused))]

/// The family's rows, fixtures and loaders, shared by its checks.
mod support;

pub use support::*;

#[cfg(feature = "qwen3-asr-reference")]
mod reference_decode;

#[cfg(feature = "qwen3-asr-reference")]
pub use reference_decode::*;

/// Where the decoder's attention falls while it writes each word.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod alignment;

/// The generated reference models, held to the onnxruntime fixture.
#[cfg(all(test, feature = "qwen3-asr-reference", feature = "gpu-tests"))]
mod reference_tests;

/// bunsen's Qwen3-ASR, stage by stage, on the base weights, against the
/// onnxruntime fixture.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod staged;

/// Transcriptions of real speech: bunsen against `transformers` and the
/// ground truth.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod speech;
