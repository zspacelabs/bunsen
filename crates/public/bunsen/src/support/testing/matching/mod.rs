//! # Matchers
//!
//! bunsen's matchers are [googletest](https://docs.rs/googletest/0.14.4)
//! matchers: each implements googletest's
//! [`Matcher`](googletest::matcher::Matcher), says whether a value matches,
//! describes what it expects, and explains how a value misses. They go into
//! `assert_that!` and `expect_that!`, compose with googletest's own
//! (`matches_pattern!`, `elements_are!`, `some`, `err`, `not`), and a failure
//! prints what was expected and what missed, not only that an assertion
//! failed.
//!
//! - [`TensorMatcher`] on a tensor: shape, dtype, values within a tolerance,
//!   finiteness, a range, per-item valid prefixes.
//! - [`ErrorMatcher`](crate::errors::testing::ErrorMatcher) on a
//!   [`BunsenError`](crate::errors::BunsenError): the category, the blame, the
//!   message, a frame, a typed cause.
//! - With the `speech` feature, the speech kits' matchers:
//!   `kits::speech::tts::driver::testing::AudioMatcher` on a clip's samples,
//!   `kits::speech::asr::driver::testing::TranscriptMatcher` on a stream's
//!   events.
//!
//! Each also has its own `assert`, which fails with googletest's report. Where
//! a value's `Debug` says nothing (burn's `Tensor` prints its handle) or too
//! much (a clip's every sample), `assert` goes through [`assert_summarized`],
//! which prints a summary in its place.
//!
//! The clause builders `ErrorMatcher`'s callers name are googletest's
//! matchers under bunsen's names: [`text`] on strings, [`value`] on values,
//! [`predicate`] on what a closure accepts, and googletest's [`not`]. They
//! and [`assert_summarized`] are `bunsen_errors::testing`'s, re-exported here
//! and in `errors::testing`.

mod tensor;

pub use bunsen_errors::testing::{
    assert_summarized,
    not,
    predicate,
    text,
    value,
};
pub use tensor::*;
