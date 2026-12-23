//! # Caramel-2 cross-check against caramel.py.
//!
//! Validates [`bunsen`]'s `VoxCPM` kit (`kits::speech::tts::voxcpm`) against
//! Cloudy's own MLX reference, caramel.py, over the pretrained checkpoint
//! (`naklecha/caramel-2`, bunsen's row [`MODEL`]), both stock voices:
//!
//! - its prompt layout over the release's tokenizer: the ids for plain text,
//!   punctuation, whitespace runs, a release tone, a free-text tone, each pause
//!   tag, a tag alone, a tone with a tag, an undeclared tag (`prompts`, on the
//!   CPU, without the weights);
//! - in float32, against caramel.py's float32 (`components`, `take`,
//!   `vocoder`): the language models' prefill over each voice's key/value
//!   prefix; the local encoder on fixed patches; the local diffusion
//!   transformer's velocity, conditional and unconditional; the flow's four
//!   preset schedules and its time tables; one patch's solve at 16 and 7 steps;
//!   [`STEPS`] steps of each take teacher-forced (each fed the reference's
//!   patch: the stop logits, the quantizer's levels, `lm_h`, `res_h`, `mu`, the
//!   patch) and free-running from the take's noise; the vocoder's audio from
//!   fixed latents, whole and streamed 2 patches a chunk;
//! - the checkpoint's three files from their headers alone, every tensor held
//!   to the model, the vocoder and the voices its config builds (`header`, on
//!   the CPU);
//! - the prefill, the components and both takes again in bf16 on CUDA, against
//!   caramel.py's own bf16 (`tests/cuda_bf16/voxcpm/voxcpm.rs`).
//!
//! A quantizer level that lands within a level bound of a rounding boundary
//! may round either way in two implementations: such a level is masked and
//! counted ([`TeacherForcedReport`], [`FreeRunReport`]). In float32 what a
//! flip reaches is gated up to the first one; in bf16, where flips are
//! common, the teacher-forced state is held over every step and the share
//! of levels that flip is bounded. A free run is compared up to its first
//! flip, which is reported.
//!
//! ## This family hosts nothing
//!
//! The checkpoint comes through bunsen's own pinned row, fetched at run time
//! into the weights cache by the tests that read it (feature
//! **`checkpoints`**), which is off by default. No Caramel-2 file is
//! committed: the fixtures are ids, states, summaries of hidden states and
//! summaries of audio (`validation/tools/gen_caramel2_fixtures.py` writes
//! them; [`fixtures`] reads them):
//!
//! - `testdata/voxcpm/voxcpm/caramel-2.prompts.safetensors`: the prompt cases'
//!   ids;
//! - `testdata/voxcpm/voxcpm/caramel-2.reference.safetensors`: caramel.py's
//!   float32 run, both takes and the components;
//! - `testdata/voxcpm/voxcpm/caramel-2.reference_bf16.safetensors`: the same in
//!   bfloat16;
//! - `testdata/voxcpm/voxcpm/caramel-2.vocoder.safetensors`: the vocoder's
//!   audio from take A's float32 patches.
//!
//! Every tolerance is named, and its worst measurement is in the ledger,
//! `validation/tolerances.yml` (scope `tts::voxcpm::voxcpm`).
//!
//! `cargo validate` (`validation/tools/validate`) runs this family under a
//! profile (`validation/models.yml`). Every test of the model has its id in
//! its path (`take::caramel_2::ar_steps`):
//!
//! ```sh
//! cd validation && cargo validate run --profile medium-core --select tts::voxcpm::voxcpm
//! ```

#![cfg_attr(not(feature = "checkpoints"), allow(unused))]

/// The family's rows, fixtures, loaders and comparisons, shared by its
/// checks.
mod support;

pub use support::*;

pub mod fixtures;

#[cfg(all(test, feature = "checkpoints"))]
mod prompts;

#[cfg(all(test, feature = "checkpoints"))]
mod headers;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod components;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod take;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod vocoder;
