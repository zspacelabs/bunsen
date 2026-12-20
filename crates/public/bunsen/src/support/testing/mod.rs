//! # Test support
//!
//! What bunsen's own tests are written with, published for the tests of code
//! built on bunsen. This module exists only with the `testing` feature (and
//! in bunsen's own unit tests). The feature also turns on `flex`, the CPU
//! backend behind [`cpu_device`].
//!
//! **The test vocabulary is public.** A helper a test of bunsen's is written
//! with (an assertion, a matcher, a fixture reader, a toy harness, a toy
//! model's builder) is `pub` under `testing`, documented, in the `testing`
//! module of what it tests (`kits::images::support::testing`,
//! `blocks::transformers::models::language_decoder::testing`), never
//! `#[cfg(test)]` or `pub(crate)`: a user's tests of code built on bunsen
//! check it the way bunsen's own do. A model's private seam a test reaches
//! into is not vocabulary, and stays crate-local.
//!
//! # Test devices
//!
//! A test takes its device from one of two functions, not from a concrete
//! backend:
//!
//! - [`performance_device`] is for anything that does tensor math. It is the
//!   best accelerator that this build of bunsen enables, by feature: `cuda`,
//!   then `metal`, then `vulkan`, then `wgpu`. With none of them it is
//!   [`cpu_device`]. One suite then runs on whichever backend a developer
//!   builds, with no per-backend copies of the tests. `BURN_DEVICE` in the
//!   environment overrides the choice, through burn's `Device::default()`.
//! - [`cpu_device`] is `Flex`, the CPU backend, always present under `testing`.
//!   It is for trivial plumbing tests: setup and teardown, config round trips,
//!   shape bookkeeping. It is not a numerical reference, and a test does not
//!   move to it to get trustworthy numbers.
//!
//! A test that trains, or checks a training-only path, calls `.autodiff()` on
//! the device before building its module and inputs.
//!
//! **The CPU fallback is silent.** Without a backend feature on bunsen,
//! `performance_device()` *is* the CPU. A bare `cargo test` builds and passes
//! every test written against it without touching a GPU, so a regression that
//! only an accelerator shows passes too. Run tensor tests with a backend
//! feature: `cargo test -p bunsen --features wgpu`. A dependent forwards it
//! as `bunsen/wgpu`; enabling `burn/wgpu` alone leaves the choice on the CPU.
//!
//! **Tolerances, not bit-exactness.** A test written against
//! `performance_device()` runs on whatever backend the developer has, and
//! backends do not agree bit for bit: kernels reduce in different orders, and
//! the CUDA backend compiles its kernels with fast math (`cubecl`'s CUDA
//! runtime turns `fast_math` on). Compare computed floats within a tolerance,
//! with [`assert_tensors_close`] or [`assert_tensor_close_to_vec`]. Keep exact
//! comparisons for values that are only uploaded, copied or rearranged.
//!
//! **Which tolerance.** A model-level test (a toy, a whole forward) uses
//! burn's `Tolerance::default()`. A tight tolerance is for a component test
//! whose reference values it controls exactly, and is a
//! [`NamedTolerance`], which may be looser on one backend: [`IDENTICAL`]
//! (moved values), [`ROUNDING`] (the same arithmetic up to rounding),
//! [`REORDER`] (one computation in two orders), [`TOY`] (a toy against its
//! float64 reference). CUDA, whose fast math and TF32 matmuls round
//! differently, gets its own values, measured over the suite: burn's default
//! for [`ROUNDING`], and looser ones for [`REORDER`] and [`TOY`]. A test with
//! a tolerance of its own has no CUDA value, and may fail there. The tensor
//! assertions and [`TensorRecord::assert_matches`] resolve a named tolerance
//! on the tensor's device. A tolerance outside these says where its number
//! comes from, and a CUDA value is an `on_backend` of a [`NamedTolerance`]; a
//! check that reduces its comparison to one number (a maximum gap, a relative
//! RMS, a near-tie margin) holds it to a [`NamedBound`], per backend the same
//! way.
//!
//! **Tightening a tolerance.** With
//! [`BUNSEN_TEST_TOLERANCE_REPORT`](TOLERANCE_REPORT_ENV) naming a file, each
//! tensor assertion, record match and bound check appends a
//! [`ToleranceReportEntry`], one JSON line: its caller's location, the test
//! that ran it, the backend, the tolerance's name, and what it measured
//! ([`ToleranceMeasurement`]): for values, the largest difference, the share
//! of the tolerance the worst pair takes, whether every value passes
//! [`ROUNDING`], [`REORDER`] and [`TOY`] with ten times headroom, and the
//! relative tolerance each absolute floor would need. A test is tightened to
//! the tightest name its comparisons pass that way, on every backend it runs
//! on; a CUDA value is set from the same report run on CUDA. A check of its
//! own reports through [`NamedTolerance::report_comparison`], or an entry it
//! appends itself.
//!
//! To check that two backends agree with each other, or that a result has not
//! drifted from a recorded run, use `bunsen::audit` (the `audit` feature).
//!
//! # Toy fixtures
//!
//! A kit's toy test checks a tiny seeded model against its reference
//! implementation's answers, which `validation/tools/toy_fixture.py` writes
//! into one safetensors file with the weights. [`ToyFixture`] reads the file
//! (the `store` feature), and [`assert_io_close`] compares at the toy
//! tolerance. A decoder is checked through
//! [`DecoderToy`](crate::ops::transformers::attention::testing::DecoderToy)
//! by [`assert_decoder_toy`](crate::ops::transformers::attention::testing::assert_decoder_toy):
//! its uncached logits, then a cached decode through every KV cache storage.
//!
//! A module test that loads a fixture's state dict by hand builds its torch
//! `nn.Linear`s with [`torch_linear`] (the `[out, in]` weight transposed).
//!
//! # Seeded inputs
//!
//! [`seeded_tensor`] draws its values on the host from a seeded RNG, then
//! uploads them, so a seed gives the same values on every backend.
//! `Tensor::random` does not: it uses the backend's own RNG. A test's random
//! input is a `seeded_tensor`, whatever the test checks: a failure then
//! reproduces with the values that caused it, and comparisons across
//! backends, stored baselines and golden values see one input.
//!
//! A check on a random rate (a dropout's, a noise's) states the probability
//! and the number of draws, and [`assert_rate_close`] derives the band: six
//! standard errors, and never a band that would pass a rate of 0 or 1.
//!
//! # Device memory
//!
//! A `cargo test` binary runs all its tests in one process, so they share one
//! accelerator memory pool, and `cubecl`'s pools grow without giving pages
//! back on their own. A suite whose tests each load a model can fill the card,
//! and the out-of-memory error then lands in some later test. So a test on
//! [`performance_device`] opens with [`guarded_performance_device`], the
//! device and a [`DeviceMemoryGuard`] on it, and is `#[serial]`: every one,
//! tiny toys included, and a toy (a kit's or a block's) runs there, not on
//! [`cpu_device`]. A test whose helper takes the device holds the guard
//! itself. [`release_cached_device_memory`] is the call the guard makes on
//! drop, and its docs explain the page sizing.
//!
//! **The device RNG is the process's.** `Device::seed` sets one RNG for the
//! whole process (burn 0.22: Flex's `static SEED`, `cubecl`'s global seed), and
//! `#[serial]` keeps a test from running only beside other `#[serial]` tests.
//! So every test that draws from the device RNG, through a module's random
//! init, a seed, a dropout or a noise, is `#[serial]`, and a test that seeds
//! the device sees the same draws on every run.
//!
//! # Assertions
//!
//! - [`assert_tensors_close`]: two tensors of one shape, within a burn
//!   [`Tolerance`](burn::tensor::Tolerance).
//! - [`assert_tensor_close_to_vec`]: a tensor against a row-major host buffer
//!   of `f64`, within a `Tolerance`.
//! - [`assert_close_to_vec`]: two host slices, within an absolute tolerance.
//! - [`TensorRecord`]: a reference tensor recorded compactly (shape, sums,
//!   strided samples) by a reference implementation,
//!   [`assert_matches`](TensorRecord::assert_matches) against it, and
//!   [`max_abs_error`](TensorRecord::max_abs_error), the worst sample's
//!   distance, which `assert_matches` also returns for a test to report.
//!
//! # Shapes and configs
//!
//! - [`expect_variant!`](crate::support::testing::expect_variant!): a `let ..
//!   else` whose panic names the pattern and the value it met.
//! - [`assert_config_eq`], [`config_eq`]: configs equal as their serialized
//!   form, a failure listing each differing JSON pointer.
//! - [`assert_scalar_close`]: two floats within an absolute tolerance.
//! - [`int_tensor_to_vec`], [`bool_tensor_to_vec`], with [`tensor_to_vec_as`]:
//!   tensors read back to the host.
//! - [`assert_rekeys`](crate::burner::module::testing::assert_rekeys) lives
//!   with [`Rekey`](crate::burner::module::Rekey).
//!
//! # Matchers
//!
//! [`matching`]: checks that describe themselves, as
//! [googletest](https://docs.rs/googletest/0.14.4) matchers;
//! [`TensorMatcher`](matching::TensorMatcher) is the matcher of tensors,
//! [`ErrorMatcher`](crate::errors::testing::ErrorMatcher) of errors.
//!
//! **googletest is part of this API.** bunsen's matchers implement
//! googletest's [`Matcher`](googletest::matcher::Matcher), and their clauses
//! take googletest matchers, so a test of code built on bunsen depends on the
//! same googletest. bunsen pins it exactly (`=0.14.4`), and a googletest
//! minor bump is a breaking change of the `testing` API.
//!
//! **A refusal test says what was refused.** It checks the error with an
//! `ErrorMatcher`: the category (`ErrorMatcher::constraint()`,
//! `::unsupported()`), and the constraint (`.constraint_on(owner, field)`)
//! when a `ConstraintError`
//! is the cause, else a fragment of the message; never a bare `is_err()`,
//! which passes on any error. A panicking `x` with a `try_x` twin is tested
//! through `try_x`; `#[should_panic(expected = ..)]` is for calls that only
//! panic (shape contracts, `ok_or_panic`) and for the panicking twin itself.
//!
//! # Writing tests
//!
//! New and touched tests may use googletest's assertions and matchers where
//! they read better: `assert_that!`, `expect_that!` (in a `#[gtest]` test),
//! `matches_pattern!` for an `assert!(matches!(..))`, `elements_are!` for a
//! list. A failure then prints the actual value and how it missed. `assert_eq!`
//! stays fine, and existing tests are not converted wholesale. Examples: the
//! tests of `data::builds::factory` (error matchers as values),
//! `blocks::transformers::sublayer` (`some`, `none`, `elements_are!`) and
//! `blocks::images::models::conv_net` (`matches_pattern!`).
//!
//! A matcher of a value whose `Debug` reads badly (a tensor, a clip) is
//! checked with its own `assert`, which summarizes the value; `assert_that!`
//! would print its `Debug`.
//!
//! # Speech
//!
//! Speech scoring is with the speech kits, in
//! [`kits::speech::support::testing`](crate::kits::speech::support::testing):
//! word error rates and diarization error rates.
//!
//! # Example
//!
//! A test of real tensor math, as it would sit in a `#[test] #[serial] fn`:
//!
//! ```
//! use bunsen::support::testing::{
//!     assert_tensors_close,
//!     guarded_performance_device,
//!     seeded_tensor,
//! };
//! use burn::tensor::{
//!     Distribution,
//!     Tolerance,
//! };
//!
//! let (device, _memory) = guarded_performance_device();
//!
//! let x = seeded_tensor::<2>(7, [4, 8], Distribution::Default, &device);
//! let y = (x.clone() * 3.0) / 3.0;
//! assert_tensors_close(&y, &x, Tolerance::default());
//! ```

mod common_assertions;
mod common_devices;
mod config_assertions;
mod device_memory;
mod dtype_assertions;
mod expect_variant;
mod leftover;
pub mod matching;
mod meta_assertions;
mod pieces;
mod seeded;
mod tensor_record;
#[cfg(feature = "std")]
mod testdata;
#[cfg(feature = "std")]
mod tolerance_report;
mod tolerances;
mod torch_layers;
#[cfg(feature = "store")]
mod toy_fixture;

pub use common_assertions::*;
pub use common_devices::*;
pub use config_assertions::*;
pub use device_memory::*;
pub use dtype_assertions::*;
pub use expect_variant::*;
pub use leftover::*;
pub use meta_assertions::*;
pub use pieces::*;
pub use seeded::*;
pub use tensor_record::*;
#[cfg(feature = "std")]
pub use testdata::*;
#[cfg(feature = "std")]
pub use tolerance_report::{
    TOLERANCE_REPORT_ENV,
    ToleranceMeasurement,
    ToleranceReportEntry,
};
pub use tolerances::*;
pub use torch_layers::*;
#[cfg(feature = "store")]
pub use toy_fixture::*;
