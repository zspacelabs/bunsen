//! # Voxtral Realtime cross-check against pretrained references.
//!
//! Validates [`bunsen`]'s Voxtral Realtime (`kits::speech::asr::voxtral`)
//! against an independent implementation, generated from
//! `onnx-community/Voxtral-Mini-4B-Realtime-2602-ONNX` (an export of
//! `mistralai/Voxtral-Mini-4B-Realtime-2602`) by `burn_onnx::ModelGen`, and
//! against `transformers`' own greedy decodes of real speech.
//!
//! ## This family hosts nothing, and generates nothing
//!
//! The checkpoint comes through bunsen's own pinned row, fetched at run time
//! into the weights cache by the tests that read it (feature
//! **`checkpoints`**). The generated reference comes from
//! `bind-voxtral-onnx`'s `onnx_gen`, fetched and generated at build time
//! (feature **`reference`**). Both are off by default, so a plain `cargo
//! test` here reaches no network and runs the fixture-integrity checks alone.
//!
//! `cargo validate` (`validation/tools/validate`) runs this family under a
//! profile, which chooses the model (`validation/models.yml`; it is `large`).
//! Every test of it has its id in its path
//! (`speech::voxtral_mini_4b_realtime_2602::transcribe_matches_transformers`):
//!
//! ```sh
//! cd validation && cargo validate run --profile large-core --select asr::voxtral::voxtral
//! ```
//!
//! `gpu-tests` compiles the tests that run a model on a backend, and a
//! backend feature says which.
//!
//! ## The reference is itself checked
//!
//! The export uses onnxruntime-only ops that `burn-onnx` cannot import, so
//! `bind-voxtral-onnx` rewrites them to standard ONNX first.
//! `testdata/voxtral/voxtral/onnx_reference.json` records what onnxruntime
//! computes for each *published* graph on deterministic synthetic input, and
//! `testdata/voxtral/voxtral/jfk_moon.json` what `transformers` decodes for
//! real speech (`validation/tools/gen_voxtral_fixtures.py` writes both). The
//! generated models are held to the first, so neither a defect in the rewrite
//! nor one in the ONNX import can pass for a defect in bunsen; bunsen is held
//! to both.
//!
//! ## Memory
//!
//! The fp32 decoder graph is 13.8 GB, and bunsen's model 17.6 GB in fp32:
//! never both on one 24 GB card. A test loads one model, frees it
//! (`DeviceMemoryGuard`) before the next one loads, and the tests run one at
//! a time (`#[serial]`); bunsen is compared with the reference through
//! onnxruntime's recorded run, not side by side.

#![cfg_attr(not(feature = "checkpoints"), allow(unused))]

/// The family's rows, fixtures and loaders, shared by its checks.
mod support;

pub use support::*;

#[cfg(feature = "voxtral-reference")]
mod reference_decode;

#[cfg(feature = "voxtral-reference")]
pub use reference_decode::*;

/// The generated models against onnxruntime's run of the published graphs.
#[cfg(all(test, feature = "voxtral-reference", feature = "gpu-tests"))]
mod reference_tests;

/// bunsen's model against onnxruntime's run of the published graphs.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod cross;

/// bunsen's front end, audio embeddings and decodes of real speech against
/// `transformers`'.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod speech;

/// bunsen's vocabulary and transcript parser on `transformers`' decodes.
/// Reads the bundled `tekken.json`; loads no model.
#[cfg(all(test, feature = "checkpoints"))]
mod vocabulary;
