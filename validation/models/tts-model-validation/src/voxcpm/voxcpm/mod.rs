//! # Caramel cross-check against caramel.py and the `voxcpm` package.
//!
//! Validates [`bunsen`]'s `VoxCPM` kit (`kits::speech::tts::voxcpm`) against
//! Cloudy's own MLX reference, caramel.py, and, for the parts it shares with
//! its parent model, the parent's own torch package, `voxcpm`
//! (`OpenBMB/VoxCPM`), over the pretrained checkpoints ([`ROWS`]): Caramel-2
//! (`naklecha/caramel-2`, bunsen's row [`MODEL`]) and its community
//! fine-tunes, Caramel-2 Hindi + Marathi
//! (`pratos/caramel-2-hindi-marathi`) and Caramel-2 TR
//! (`ekremcet/caramel-2-tr`), each in two of its stock voices. Every row
//! has its own reference run, its takes in its languages (Hindi and Marathi;
//! Turkish), and the model checks, the header check and the driver's round
//! trip; what the fine-tunes ship byte for byte as Caramel-2's (the
//! tokenizer, the vocoder) is checked on Caramel-2, as are the stream twin
//! and the torch cross-check:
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
//! - each row's three files from their headers alone, every tensor held to the
//!   model, the vocoder and the voices its config builds, the release's voices
//!   by name (`header`, on the CPU);
//! - the prefill, the components and both takes again in bf16 on CUDA, against
//!   caramel.py's own bf16 (`tests/cuda_bf16/voxcpm/voxcpm.rs`);
//! - in float32, against the `voxcpm` package's torch modules (the parent
//!   model's own code, Caramel-2's weights in them) on caramel.py's inputs
//!   (`voxcpm_torch`): the prefill over each voice's prefix, the local encoder,
//!   the velocity, and a `flat125` patch (voxcpm's own loop at a constant
//!   guidance weight of 1.25) at 16 and 7 steps.
//! - the TTS driver over each row ([`driver`]): the release's sample prompts in
//!   each voice, each at its tone, at the release's settings (seed 697, one
//!   take), transcribed by Whisper within a word error rate, pooled (in English
//!   for Caramel-2 and the Hindi + Marathi fine-tune, in Turkish over its
//!   card's samples for Caramel-2 TR); and a take streamed a patch a step, held
//!   to its synthesis (the release's take under the driver's default chunks,
//!   the release's 7-step stream in 2-patch chunks); in f32 and again in bf16
//!   on CUDA.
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
//! Each checkpoint comes through bunsen's own pinned row, fetched at run time
//! into the weights cache by the tests that read it (feature
//! **`checkpoints`**), which is off by default. No release's file is
//! committed: the fixtures are ids, states, summaries of hidden states and
//! summaries of audio (`validation/tools/gen_caramel2_fixtures.py` writes
//! them; [`fixtures`] reads them):
//!
//! - `testdata/voxcpm/voxcpm/caramel-2.prompts.safetensors`: the prompt cases'
//!   ids;
//! - `testdata/voxcpm/voxcpm/{row}.reference.safetensors` (`caramel-2`,
//!   `caramel-2-hindi-marathi`, `caramel-2-tr`): caramel.py's float32 run on
//!   the row's release, both takes and the components;
//! - `testdata/voxcpm/voxcpm/{row}.reference_bf16.safetensors`: the same in
//!   bfloat16;
//! - `testdata/voxcpm/voxcpm/caramel-2.vocoder.safetensors`: the vocoder's
//!   audio from take A's float32 patches;
//! - `testdata/voxcpm/voxcpm/caramel-2.torch.safetensors`: the `voxcpm` torch
//!   modules' float32 outputs on the reference's inputs
//!   (`validation/tools/gen_voxcpm_torch_fixtures.py`), and how they compare to
//!   caramel.py's.
//!
//! Every tolerance is named, and its worst measurement is in the ledger,
//! `validation/tolerances.yml` (scope `tts::voxcpm::voxcpm`).
//!
//! `cargo validate` (`validation/tools/validate`) runs this family under a
//! profile (`validation/models.yml`). Every test of a row has the row's id
//! in its path (`take::ar_steps::caramel_2_tr`):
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

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod voxcpm_torch;

#[cfg(all(feature = "checkpoints", feature = "gpu-tests"))]
pub mod driver;
