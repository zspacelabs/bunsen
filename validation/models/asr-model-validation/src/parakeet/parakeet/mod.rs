//! # Parakeet TDT cross-check against a pretrained ONNX reference.
//!
//! Validates [`bunsen`]'s Parakeet TDT implementation against an independent
//! one, generated from `istupakov/parakeet-tdt-0.6b-v3-onnx` (`NeMo`'s own
//! export of NVIDIA's `parakeet-tdt-0.6b-v3`) by `burn_onnx::ModelGen`.
//!
//! ## This family hosts nothing, and generates nothing
//!
//! The checkpoints come through bunsen's own pinned rows, fetched at run time
//! into the weights cache by the tests that read them (feature
//! **`checkpoints`**). The generated reference comes from
//! `bind-parakeet-onnx`'s `onnx_gen`, which fetches ~2.5 GB at build time
//! (feature **`reference`**). Both are off by default, so a plain `cargo
//! test` here reaches no network and runs the fixture-integrity checks alone.
//!
//! `cargo validate` (`validation/tools/validate`) runs this family under a
//! profile, which chooses the models (`validation/models.yml`). Every test of a
//! model has the model's id in its path
//! (`speech::transcribes_like_the_reference::phonon_2`,
//! `staged::parakeet_tdt_0_6b_v3::encoder_matches_reference`):
//!
//! ```sh
//! cd validation && cargo validate run --profile medium-core --select asr::parakeet::parakeet
//! ```
//!
//! `gpu-tests` compiles the tests that run a model on a backend, and a
//! backend feature says which.
//!
//! `PARAKEET_ONNX_ENCODER`, `PARAKEET_ONNX_ENCODER_DATA` and
//! `PARAKEET_ONNX_DECODER_JOINT` point the build at local files instead; they
//! are read by `bind-parakeet-onnx`'s build script, not this family's.
//!
//! ## The reference is itself checked
//!
//! `testdata/parakeet/parakeet/onnx_reference.json` records what onnxruntime,
//! the export's own runtime, computes for each graph on deterministic synthetic
//! input (`validation/tools/gen_parakeet_fixtures.py` writes it). The
//! `reference` tests hold the generated models to it, so a defect in the ONNX
//! import cannot pass for a defect in bunsen, or hide one.

#![cfg_attr(not(feature = "checkpoints"), allow(unused))]

/// The family's rows, fixtures and loaders, shared by its checks.
mod support;

pub use support::*;

/// The generated reference models, held to the onnxruntime fixture.
#[cfg(all(test, feature = "parakeet-reference", feature = "gpu-tests"))]
mod reference_tests;

/// bunsen's Parakeet, stage by stage, against the generated reference.
#[cfg(all(
    test,
    feature = "checkpoints",
    feature = "parakeet-reference",
    feature = "gpu-tests"
))]
mod staged;

/// Transcriptions of real speech: bunsen against the references and the
/// ground truth.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod speech;
