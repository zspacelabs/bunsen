//! # Testing errors
//!
//! Matchers that check the parts of a
//! [`BunsenError`](crate::BunsenError) a test cares about, as
//! googletest matchers: the category, the blame, the message, a frame, the
//! details, the report, a typed cause. A test pins what it is about and nothing
//! else, and a failure says what was expected, what missed, and prints the
//! error's full report.
//!
//! This module exists with the `testing` feature.
//!
//! ```
//! use bunsen_errors::{
//!     BunsenError,
//!     BunsenResult,
//!     LookupError,
//!     LookupProblem,
//!     ResultContext,
//!     testing::{
//!         ErrorMatcher,
//!         predicate,
//!     },
//! };
//!
//! fn lookup_set(name: &str) -> BunsenResult<()> {
//!     Err(BunsenError::absent(
//!         LookupError::missing("shard set", name)
//!             .with_candidates(["tiny", "small"]),
//!     ))
//!     .context("loading the corpus")
//! }
//!
//! ErrorMatcher::absent()
//!     .message_contains("no shard set")
//!     .frame_contains("loading")
//!     .cause(predicate("a missing \"large\"", |c: &LookupError| {
//!         c.problem == LookupProblem::Missing && c.key == "large"
//!     }))
//!     .assert_err(&lookup_set("large"));
//! ```
//!
//! [`ErrorMatcher`] is a googletest
//! [`Matcher`](googletest::matcher::Matcher) on `&BunsenError`, built as a
//! fluent list of clauses, each a googletest matcher on one part of the
//! error. It goes into `assert_that!` and `expect_that!` (under `err(..)` for
//! a result) as well as through its own [`assert`](ErrorMatcher::assert) and
//! [`assert_err`](ErrorMatcher::assert_err). A clause takes any googletest
//! matcher on its part: `matches_pattern!` on a typed cause, or the named
//! builders here, [`text`] on strings, [`value`] on values, [`predicate`] on
//! what a closure accepts, and googletest's [`not`]. A `predicate` takes any
//! closure, which is where a test binds the fields of a typed cause it cares
//! about.
//!
//! [`assert_summarized`] asserts a googletest matcher with a summary of the
//! value in place of its `Debug`, for the matchers of values whose `Debug`
//! says nothing or too much (bunsen's `TensorMatcher` and its speech kits'
//! matchers assert through it).
//!
//! A matcher per category reads as the error's own constructor
//! (`ErrorMatcher::constraint()` for `BunsenError::constraint`), and matches
//! at any blame; [`blame`](ErrorMatcher::blame) pins the blame where a test is
//! about it. [`constraint_on`](ErrorMatcher::constraint_on) matches a refusal
//! by the
//! [`ConstraintError`](crate::ConstraintError) it carries, so a test
//! need not match the message's words.

mod error_matcher;
mod shims;
mod summarized;

pub use error_matcher::*;
pub use googletest::matchers::not;
pub use shims::*;
pub use summarized::*;
