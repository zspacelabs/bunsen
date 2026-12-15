//! # Errors
//!
//! [`BunsenError`] is the crate-wide error type, and [`BunsenResult`] the
//! result that carries it. An error is:
//!
//! - a [category](BunsenErrorCategory): what happened;
//! - a [blame](BunsenBlame): who must change for the operation to succeed;
//! - a one-line message: what went wrong;
//! - optional multi-line details: the evidence, such as a diff or a dump;
//! - the [frames](Frame) of context it gathered on its way up: what the code
//!   was doing;
//! - an optional cause: a typed fact, such as a [`LookupError`], or a foreign
//!   error.
//!
//! Its `Display` is one line, the frames then the message. Its
//! [report](BunsenError::report) (`{:#}`, `Debug`) is the full, multi-line
//! form, headed `error[{category}/{blame}]: {message}`.
//!
//! # Categories and blame
//!
//! An error answers two questions separately. **What happened** is its
//! category, which the site that raises it always knows. **Who must change**
//! is its blame, which often only a layer further up knows: a check on a
//! config cannot tell whether a program built the config or a person wrote
//! it.
//!
//! | Category | What happened | Default blame |
//! |----------|---------------|---------------|
//! | [`Constraint`](BunsenErrorCategory::Constraint) | a stated rule broke | `Caller` |
//! | [`Invariant`](BunsenErrorCategory::Invariant) | an internal assumption broke | `Bunsen` |
//! | [`Refused`](BunsenErrorCategory::Refused) | a setting forbids it | `User` |
//! | [`Mismatch`](BunsenErrorCategory::Mismatch) | a check against an expectation differs | `Resource` |
//! | [`Absent`](BunsenErrorCategory::Absent) | a key did not resolve | `User` |
//! | [`Transient`](BunsenErrorCategory::Transient) | not reachable now | `Environment` |
//! | [`Malformed`](BunsenErrorCategory::Malformed) | present, but not what was expected | `Resource` |
//! | [`Unsupported`](BunsenErrorCategory::Unsupported) | a valid request this code or build does not do | `Bunsen` (not a bug) |
//! | [`Sys`](BunsenErrorCategory::Sys) | the host failed | `Environment` |
//! | [`Other`](BunsenErrorCategory::Other) | not classified; a bail-out | `Unknown` |
//!
//! | Blame | Who must change |
//! |-------|-----------------|
//! | [`Caller`](BunsenBlame::Caller) | the calling code |
//! | [`Bunsen`](BunsenBlame::Bunsen) | bunsen's own code |
//! | [`User`](BunsenBlame::User) | a person: a flag, a path, a config they wrote, text they typed |
//! | [`Resource`](BunsenBlame::Resource) | content that was fetched or read |
//! | [`Environment`](BunsenBlame::Environment) | the network, the host |
//! | [`Unknown`](BunsenBlame::Unknown) | not known here: a boundary should set it |
//!
//! A raising site picks the category; its constructor gives the category's
//! [default blame](BunsenErrorCategory::default_blame). Two calls change the
//! blame, and each change is recorded with its location, which the report
//! prints:
//!
//! - [`with_blame`](BunsenError::with_blame) sets it outright: the site knows
//!   who must change, such as a binary checking a flag
//!   (`with_blame(BunsenBlame::User)`), or code that passed a name it built
//!   itself (`with_blame(BunsenBlame::Caller)`).
//! - [`blame_passed`](BunsenError::blame_passed) is the boundary move: "the
//!   value I passed came from there". It changes only a `Caller` or `Unknown`
//!   blame, never `Bunsen`, `User`, `Resource` or `Environment`, so a boundary
//!   cannot relabel bunsen's own bugs, or a failure of the world, as its
//!   input's fault. Code that reads a config file, parses a command line, or
//!   loads a checkpoint, and passes the values on, calls
//!   `blame_passed(BunsenBlame::User)` on what comes back.
//!
//! What a generic consumer does follows from the pair:
//!
//! - a **bug** ([`is_bug`](BunsenError::is_bug)): blame `Caller` or `Bunsen`,
//!   and category not `Unsupported`. Escalate it, or panic in an `x` twin; a
//!   bug captures a backtrace;
//! - **retry** ([`is_retryable`](BunsenError::is_retryable)): `Transient`;
//! - **fall back** ([`is_fallback`](BunsenError::is_fallback)): `Absent` or
//!   `Unsupported`, to another source or path;
//! - otherwise **report** it, to whoever the blame names.
//!
//! [`exit_code`](BunsenError::exit_code) maps the pair to a process exit code.
//!
//! Choosing between categories:
//!
//! - **`Constraint` or `Invariant`.** A rule documented by the function that
//!   checks it, in its `# Errors` or `# Panics` section, or carried by a
//!   [`ConstraintError`], is a `Constraint`, whoever's value broke it. An
//!   assumption of bunsen's own logic, which no caller could break, is an
//!   `Invariant`.
//! - **`Refused` or `Mismatch`.** A setting that forbids an otherwise valid
//!   operation (downloads off, an offline cache, a memory budget) is `Refused`.
//!   A check of values against an expectation (a baseline, a pinned digest, an
//!   audit) that finds a difference is `Mismatch`.
//! - **`Absent`, `Malformed` or `Transient`.** A key that did not resolve, in a
//!   table, a file system or a server, is `Absent`, with a [`LookupError`]
//!   cause. Something present but wrong is `Malformed`; a key missing inside a
//!   document makes the document `Malformed`. Not reachable now is `Transient`.
//! - **`Unsupported` or `Sys`.** A valid request this code or build does not do
//!   is `Unsupported`. The host failing is `Sys`.
//! - **`Other`** when none of these is clear, usually for a foreign error whose
//!   meaning cannot be seen. It is a bail-out, not a category of failure.
//!
//! # Building an error
//!
//! Each category has a constructor that takes a message, at the category's
//! default blame: [`constraint`](BunsenError::constraint),
//! [`invariant`](BunsenError::invariant), [`refused`](BunsenError::refused),
//! [`mismatch`](BunsenError::mismatch), [`transient`](BunsenError::transient),
//! [`malformed`](BunsenError::malformed),
//! [`unsupported`](BunsenError::unsupported), [`sys`](BunsenError::sys); and
//! [`new`](BunsenError::new) takes the category. [`absent`](BunsenError::absent)
//! takes a [`LookupError`], and [`other`](BunsenError::other) a foreign
//! error. [`with_details`](BunsenError::with_details) adds the evidence.
//!
//! A typed cause carries the facts a caller may want to read. The shared
//! cause types convert with `From`, and pick their own category:
//!
//! | Cause | Category | Use |
//! |-------|----------|-----|
//! | [`ConstraintError`] | `Constraint` | a value broke a [`Rule`]: zero, out of range, not a multiple, two fields that disagree |
//! | [`LookupError`] | `Absent` | a key did not resolve, with the keys there are |
//! | [`DigestMismatch`] | `Mismatch` | bytes are not what was pinned |
//! | [`ValueMismatch`] | `Mismatch` | a verification found values that differ |
//! | [`SlicingError`] | `Constraint` | slices that do not fit a shape |
//! | [`Multiple`] | one member's pair | several failures as one |
//!
//! A [`ParseError`] has no category of its own: the site says whether the
//! text was outside data (`Malformed`) or a value breaking a rule
//! (`Constraint`, blamed on whoever supplied it), with
//! [`from_cause`](BunsenError::from_cause). `from_cause` builds an error of
//! any category from any cause, with the cause's `Display` as the message;
//! [`from_detailed`](BunsenError::from_detailed) does the same for a
//! [`Detailed`] cause, whose details become the error's.
//! [`with_cause`](BunsenError::with_cause) attaches a cause under a message of
//! the error's own.
//!
//! A foreign error is sorted by what it means. An `io::Error` goes through
//! [`sys_at`] (with the path it was about) or [`sys_op`] (without one), which
//! sort it by its `io::ErrorKind`: a missing or forbidden path is `Absent`, a
//! timeout is `Transient`, and the rest is `Sys`. There is no
//! `From<io::Error>`, because a bare `?` could not say which path failed. A
//! foreign error with no better category is [`other`](BunsenError::other).
//!
//! ```
//! use bunsen::errors::{
//!     BunsenBlame,
//!     BunsenError,
//!     BunsenErrorCategory,
//!     BunsenResult,
//!     ConstraintError,
//!     Rule,
//!     sys_at,
//! };
//!
//! fn check_hop(hop: usize) -> BunsenResult<()> {
//!     if hop == 0 {
//!         return Err(ConstraintError::new(
//!             "StftConfig",
//!             "hop",
//!             Rule::ZeroOrEmpty,
//!         )
//!         .into());
//!     }
//!     Ok(())
//! }
//!
//! fn read_vocab(path: &str) -> BunsenResult<String> {
//!     std::fs::read_to_string(path).map_err(sys_at("read", path))
//! }
//!
//! let e = check_hop(0).unwrap_err();
//! assert_eq!(e.category(), BunsenErrorCategory::Constraint);
//! assert_eq!(e.blame(), BunsenBlame::Caller);
//! assert!(e.is_bug());
//!
//! // The hop came from a flag: the boundary passes the blame to the user.
//! let e = e.blame_passed(BunsenBlame::User);
//! assert!(!e.is_bug());
//!
//! let e = read_vocab("/no/such/vocab").unwrap_err();
//! assert_eq!(e.category(), BunsenErrorCategory::Absent);
//! assert!(e.is_fallback());
//! assert!(BunsenError::transient("the hub timed out").is_retryable());
//! ```
//!
//! # Context and details
//!
//! A layer an error passes through adds a [frame](Frame) saying what it was
//! doing, with [`ResultContext::context`] (or
//! [`with_context`](ResultContext::with_context), to build the text only on
//! error). A frame is narrative: it prints, and nothing should branch on it.
//! [`context_details`](ResultContext::context_details) adds a frame with
//! multi-line details, for evidence a higher layer holds, such as the event
//! an audit was checking. Context never changes the category or the blame,
//! and records the source location of the call.
//!
//! ```
//! use bunsen::errors::{
//!     BunsenBlame,
//!     BunsenError,
//!     BunsenResult,
//!     ResultContext,
//! };
//!
//! fn load_block() -> BunsenResult<()> {
//!     Err(BunsenError::constraint("stride is zero")
//!         .with_details("stride: 0\nkernel: 3"))
//! }
//!
//! let e = load_block()
//!     .context("block 3")
//!     .with_context(|| format!("loading {:?}", "resnet18"))
//!     .blame_passed(BunsenBlame::User)
//!     .unwrap_err();
//!
//! // One line: the frames, outermost first, then the message.
//! assert_eq!(
//!     e.to_string(),
//!     "loading \"resnet18\": block 3: stride is zero"
//! );
//!
//! // The report: category and blame, message, location, details, blame
//! // changes, frames, causes.
//! let report = format!("{e:#}");
//! assert!(report.starts_with("error[Constraint/User]: stride is zero"));
//! assert!(report.contains("  | kernel: 3"));
//! assert!(report.contains("  blame Caller -> User at "));
//! assert!(report.contains("  while block 3 ("));
//! ```
//!
//! # Handling errors
//!
//! A **generic** consumer reads only the category and blame, through
//! [`is_bug`](BunsenError::is_bug), [`is_retryable`](BunsenError::is_retryable)
//! and [`is_fallback`](BunsenError::is_fallback).
//!
//! A **specialist** with its own recovery strategy reads the category and a
//! cause type it knows, with [`find`](BunsenError::find), which walks the
//! cause chain. The cache's mirror loop is one: a download whose digest does
//! not match is a `Mismatch` to everyone else, but to the cache its
//! `DigestMismatch` from a download says "try the next mirror". A subsystem
//! that needs such handling defines its own cause type, with a
//! `From<Cause> for BunsenError` that picks the category from the variant, so
//! category and cause cannot disagree.
//!
//! Keep the chain intact: add context with `context`, never by formatting an
//! error into a new message, and hold the members of an aggregate as
//! `BunsenError` values in a [`Multiple`]. `find` cannot see through text.
//!
//! # Convention: `try_x` and `x`
//!
//! A fallible operation comes as a pair:
//!
//! - `try_x` returns a [`BunsenResult`]. Input that can be wrong (a config, a
//!   file, a user's spec) is reported here, as an error of the category it is,
//!   and not as a panic.
//! - `x` (or `expect_x`) is its panicking twin, for a caller that cannot
//!   recover or knows the input is good. It calls `try_x` and unwraps with
//!   [`ok_or_panic`](WithOkOrPanic::ok_or_panic), which panics with the error's
//!   report.
//!
//! The pairs in bunsen include:
//!
//! - [`ModuleInit::try_init`] / `init`;
//! - [`ToStructureConfig::try_to_structure`] / `to_structure`;
//! - [`XmlModuleTree::try_select`] / `select`;
//! - [`try_probability`] / [`expect_probability`];
//! - [`try_point_bounds_check`] / [`expect_point_bounds_check`].
//!
//! ```
//! use bunsen::errors::{
//!     BunsenErrorCategory,
//!     BunsenResult,
//!     ConstraintError,
//!     WithOkOrPanic,
//! };
//!
//! /// Parses a width, which must be a positive integer.
//! ///
//! /// # Errors
//! /// `Constraint`, with a [`ConstraintError`] cause, for a spec that is not
//! /// a positive integer.
//! fn try_parse_width(spec: &str) -> BunsenResult<usize> {
//!     match spec.parse::<usize>() {
//!         Ok(width) if width > 0 => Ok(width),
//!         _ => Err(ConstraintError::out_of_range(
//!             "width",
//!             "",
//!             format!("{spec:?}"),
//!             "positive integers",
//!         )
//!         .into()),
//!     }
//! }
//!
//! /// Parses a width, which must be a positive integer, or panics.
//! fn parse_width(spec: &str) -> usize {
//!     try_parse_width(spec).ok_or_panic()
//! }
//!
//! assert_eq!(parse_width("640"), 640);
//! assert_eq!(
//!     try_parse_width("0").unwrap_err().category(),
//!     BunsenErrorCategory::Constraint
//! );
//! ```
//!
//! A long-running service, or one that loads and runs graphs dynamically,
//! calls the `try_x` half and contains bugs in its run container, logging the
//! report.
//!
//! # Testing errors
//!
//! `errors::testing` (feature `testing`) holds `ErrorMatcher`, which checks
//! only the parts of an error a test cares about: the category, the blame, the
//! message, a frame, the details, a typed cause. It replaces matching on the
//! whole error, which `BunsenError` does not support: it is `Clone`, but not
//! `PartialEq`.
//!
//! [`ModuleInit::try_init`]: crate::burner::module::ModuleInit::try_init
//! [`ToStructureConfig::try_to_structure`]: crate::burner::module::ToStructureConfig::try_to_structure
//! [`XmlModuleTree::try_select`]: crate::burner::module::reflection::XmlModuleTree::try_select
//! [`try_probability`]: crate::support::validators::try_probability
//! [`expect_probability`]: crate::support::validators::expect_probability
//! [`try_point_bounds_check`]: crate::zspace::try_point_bounds_check
//! [`expect_point_bounds_check`]: crate::zspace::expect_point_bounds_check

#[cfg(any(test, feature = "testing"))]
pub mod testing;

mod blame;
mod bunsen_error;
mod category;
mod constraint_error;
mod detailed;
mod digest_mismatch;
#[cfg(feature = "std")]
mod foreign;
mod frame;
mod lookup_error;
mod multiple;
mod parse_error;
mod report;
mod result_ext;
mod slicing_error;
mod value_mismatch;

pub use blame::*;
pub use bunsen_error::*;
pub use category::*;
pub use constraint_error::*;
pub use detailed::*;
pub use digest_mismatch::*;
#[cfg(feature = "std")]
pub use foreign::*;
pub use frame::*;
pub use lookup_error::*;
pub use multiple::*;
pub use parse_error::*;
pub use report::*;
pub use result_ext::*;
pub use slicing_error::*;
pub use value_mismatch::*;
