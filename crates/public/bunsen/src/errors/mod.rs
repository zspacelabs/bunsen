//! # Errors
//!
//! [`BunsenError`] is the crate-wide error type, and [`BunsenResult`] the
//! result that carries it. The error model is its own crate,
//! [`bunsen_errors`], with no burn dependency; this module re-exports all of
//! it, so `bunsen::errors::X` and `bunsen_errors::X` are the same item, and
//! [`find`](BunsenError::find) and the test matchers work across crates that
//! name either. The crate's docs are the model's reference: what an error is,
//! how to choose its category and blame, how to build, wrap, aggregate and
//! handle one. This module adds what is bunsen's own.
//!
//! # Categories and blame
//!
//! An error answers what happened (its [category](BunsenErrorCategory)) and
//! who must change (its [blame](BunsenBlame)): the tables and the rules for
//! choosing each are in [the crate docs](bunsen_errors#categories-and-blame).
//! Within bunsen:
//!
//! - Every error bunsen raises has a category: bunsen never raises
//!   [`Other`](BunsenErrorCategory::Other), and its `clippy.toml` disallows
//!   [`BunsenError::other`] inside the crate.
//! - bunsen's binaries exit with [`exit_code`](BunsenError::exit_code), and
//!   print the [brief report](Report::brief) for a failure that is not a bug.
//!
//! # Building an error
//!
//! The constructors, the cause types and [`BunsenCause`] are in
//! [the crate docs](bunsen_errors#building-an-error). bunsen adds cause types
//! of its own beside the code that raises them, among them:
//!
//! | Cause | Category | Use |
//! |-------|----------|-----|
//! | [`SlicingError`] | `Constraint` | slices that do not fit a shape; the shape and slices are the details |
//! | [`ValueMismatch::ShapeContract`] | `Constraint` | a shape broke its [`ShapeContract`]; its `try_` checks report it |
//! | [`TensorKeySetError`] | `Malformed` | a checkpoint's tensors are not a module's parameters: parameters no tensor loads, tensors with no parameter |
//!
//! # Convention: `try_x` and `x`
//!
//! A fallible operation comes as a pair: `try_x` returns a [`BunsenResult`],
//! and `x` (or `expect_x`) is its panicking twin, which unwraps with
//! [`ok_or_panic`](WithOkOrPanic::ok_or_panic)
//! ([the convention](bunsen_errors#convention-try_x-and-x)). The pairs in
//! bunsen include:
//!
//! - [`ModuleInit::try_init`] / `init`;
//! - [`ToStructureConfig::try_to_structure`] / `to_structure`;
//! - [`XmlModuleTree::try_select`] / `select`;
//! - [`ShapeContract::try_unpack_shape`] / `unpack_shape`, and
//!   `try_assert_shape` / `assert_shape`;
//! - [`try_probability`] / [`expect_probability`];
//! - [`try_point_bounds_check`] / [`expect_point_bounds_check`];
//! - [`DynTensor::try_slice`] / `slice`, and the same pairs for `slice_dyn`,
//!   `slice_assign`, `slice_assign_dyn` and `from_data`.
//!
//! Fallible constructors and builder steps are `try_new` and `try_with_x`
//! ([`AsrStreamDriver::try_new`], [`DeferredBuild::try_with_overlay`]); the
//! `default_x_factory` functions do not fail, and panic on a bunsen bug.
//!
//! A `check_x` returns a [`BunsenResult`]
//! ([`TransformersConfigJson::check_eq`]); an `assert_x` panics (the toy
//! harnesses under each `testing` module).
//!
//! # Testing errors
//!
//! `errors::testing` (feature `testing`) holds `ErrorMatcher`, which checks
//! only the parts of an error a test cares about; it is
//! `bunsen_errors::testing`, re-exported.
//!
//! [`ModuleInit::try_init`]: crate::burner::module::ModuleInit::try_init
//! [`ToStructureConfig::try_to_structure`]: crate::burner::module::ToStructureConfig::try_to_structure
//! [`XmlModuleTree::try_select`]: crate::burner::module::reflection::XmlModuleTree::try_select
//! [`ShapeContract`]: crate::contracts::ShapeContract
//! [`TensorKeySetError`]: crate::data::formats::TensorKeySetError
//! [`ShapeContract::try_unpack_shape`]: crate::contracts::ShapeContract::try_unpack_shape
//! [`try_probability`]: crate::support::validators::try_probability
//! [`expect_probability`]: crate::support::validators::expect_probability
//! [`try_point_bounds_check`]: crate::zspace::try_point_bounds_check
//! [`expect_point_bounds_check`]: crate::zspace::expect_point_bounds_check
//! [`TransformersConfigJson::check_eq`]: crate::kits::support::transformers::interop::TransformersConfigJson::check_eq
//! [`DynTensor::try_slice`]: crate::burner::tensor::dynamic::DynTensor::try_slice
//! [`AsrStreamDriver::try_new`]: crate::kits::speech::asr::driver::AsrStreamDriver::try_new
//! [`DeferredBuild::try_with_overlay`]: crate::data::builds::DeferredBuild::try_with_overlay

pub use bunsen_errors::*;

pub use crate::zspace::SlicingError;
