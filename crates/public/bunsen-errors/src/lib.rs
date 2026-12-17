#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(missing_docs)]
// The paths that name `core` or `alloc` where those hold the item, so the
// `std::` paths left are the uses a `no_std` build has to gate.
#![warn(
    clippy::std_instead_of_core,
    clippy::std_instead_of_alloc,
    clippy::alloc_instead_of_core
)]
//! # bunsen-errors
//!
//! The error model of [bunsen](https://crates.io/crates/bunsen), without
//! burn. bunsen re-exports it as `bunsen::errors`: the types are the same
//! under both paths, so a crate that raises or reads bunsen's errors without
//! needing its tensors depends on this one alone, and
//! [`find`](BunsenError::find) and the test matchers work across both.
//!
//! [`BunsenError`] is the error type, and [`BunsenResult`] the result that
//! carries it. An error is:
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
//! form, headed `error[{category}/{blame}]: {message}`, for whoever debugs
//! the failure. The [brief report](Report::brief) is the same without the
//! source locations, the blame changes and the backtrace, for the person who
//! supplied the input: a binary prints it for a failure that is not a bug,
//! and the full report for a bug or when asked to be verbose.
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
//!   who must change.
//! - [`blame_passed`](BunsenError::blame_passed) is the boundary move: "the
//!   value I passed came from there". It changes only a `Caller` or `Unknown`
//!   blame, never `Bunsen`, `User`, `Resource` or `Environment`, so a boundary
//!   cannot relabel bunsen's own bugs, or a failure of the world, as its
//!   input's fault.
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
//! [`exit_code`](BunsenError::exit_code) maps the pair to a process exit code,
//! sysexits-style, which bunsen's binaries exit with.
//!
//! ## Choosing the category
//!
//! - **`Constraint` or `Invariant`.** A rule documented by the function that
//!   checks it, in its `# Errors` or `# Panics` section, or carried by a
//!   [`ConstraintError`], is a `Constraint`, whoever's value broke it. An
//!   assumption of bunsen's own logic, which no caller could break, is an
//!   `Invariant`. A value outside a documented range is a
//!   [`ConstraintError::out_of_range`]; a required value that is unset breaks
//!   [`Rule::Missing`].
//! - **A computed value that breaks its own postcondition** (a non-finite
//!   output, a decode out of its range) is a `Constraint`, with a
//!   [`ConstraintError`] cause naming the value and the rule. Its blame is
//!   `Unknown` unless the site knows: `Bunsen` where bunsen's own math
//!   guarantees the rule. It is not `Malformed`: the value was computed, not
//!   read.
//! - **`Refused` or `Mismatch`.** A setting that forbids an otherwise valid
//!   operation (downloads off, an offline cache, a memory budget) is `Refused`.
//!   A check of values against an expectation (a baseline, a pinned digest, an
//!   audit) that finds a difference is `Mismatch`.
//! - **`Absent`.** A name someone asked for that does not resolve (a key in a
//!   table, a file, a URL) is `Absent`, with a [`LookupError`] cause: the
//!   namespace, the name, and, for a table, the names there are, which a tool's
//!   "did you mean" reads. Its default blame is the `User`'s; a key the program
//!   built itself that misses is set to the `Caller`'s at its site. An index
//!   past the end of a table is a [`LookupError::out_of_range`], and a declared
//!   optional value that is unset a [`LookupProblem::Absent`]. A value that is
//!   there but badly formed (a flag's syntax, a language tag that does not
//!   parse) is a `Constraint`, not `Absent`.
//! - **`Malformed`.** Something read from outside the program that is present
//!   but not what was expected is `Malformed`. A key missing inside an external
//!   document makes the document wrong, so it is `Malformed`, even when the
//!   reader looks the key up in a map; a missing file itself is `Absent`
//!   ([`sys_at`] sorts `NotFound` so).
//! - **`Unsupported` or `Malformed`.** A valid instance of an outside format
//!   that bunsen does not build is `Unsupported`. One that is not a valid
//!   instance, or does not match the model it declares (a checkpoint with
//!   tensors the model has no parameter for), is `Malformed`. A model that
//!   lacks a capability (it clones no voices, it has no classifier head) is
//!   `Unsupported`, and the site sets the blame to the `Resource`: another
//!   model would do. A request that needs a cargo feature this build lacks is
//!   `Unsupported`, blamed on the `Caller`, with a [`FeatureMissing`] cause
//!   naming the feature.
//! - **`Transient` or `Sys`.** Not reachable now is `Transient`. The host
//!   failing (a full disk, a thread that would not spawn, a device error) is
//!   `Sys`.
//! - **`Other`** is the bail-out for code that cannot see a foreign error's
//!   meaning: [`other`](BunsenError::other), for a downstream `map_err`. bunsen
//!   itself does not raise it (its `clippy.toml` disallows `BunsenError::other`
//!   there): every error bunsen raises has a category. An empty [`Multiple`] is
//!   `Other`, having no member to take a pair from.
//!
//! ## Setting the blame
//!
//! - **A site that knows sets it.** Where a site knows who must change, it says
//!   so with `with_blame`: a binary's check on a flag
//!   (`with_blame(BunsenBlame::User)`), a key the code built itself that misses
//!   (`with_blame(BunsenBlame::Caller)`), a model that lacks a capability
//!   (`with_blame(BunsenBlame::Resource)`). Otherwise it states none, and the
//!   error carries the category's default.
//! - **A boundary passes it.** Code that takes a value from somewhere and
//!   passes it on calls `blame_passed` on the errors that come back, naming
//!   where the value came from: `User` for what a person supplied (a flag, a
//!   path, a config they wrote, text they typed); `Resource` for content that
//!   was fetched or read (a checkpoint, its `config.json`). A model a person
//!   named is their input, so a load passes its errors to the `User`; what a
//!   reader already blamed on the `Resource` stays so.
//! - **A binary states `User` blame at each input site**, not once at `main`:
//!   its own checks on what a person supplied raise with
//!   `with_blame(BunsenBlame::User)`, and its calls that carry such a value
//!   into bunsen add `blame_passed(BunsenBlame::User)`. A blanket change at
//!   `main` would blame the person for the binary's own bugs.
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
//! takes a [`LookupError`] (as the `LookupError`'s `into()` does), and
//! [`other`](BunsenError::other) a foreign error. [`with_details`](BunsenError::with_details) adds the evidence.
//!
//! A typed cause carries the facts a caller may want to read. A cause type
//! that knows what error it is implements [`BunsenCause`]: its
//! [`category`](BunsenCause::category), its
//! [`blame`](BunsenCause::blame) (the category's default unless it says
//! otherwise), and its multi-line [`details`](BunsenCause::details). Every
//! `BunsenCause` converts with `From`, so `?` and `.into()` build the error:
//! the cause's `Display` is the message, its pair and details are the
//! error's, and the cause stays reachable with [`find`](BunsenError::find).
//! The shared cause types are `BunsenCause`s:
//!
//! | Cause | Category | Use |
//! |-------|----------|-----|
//! | [`ConstraintError`] | `Constraint` | a value broke a [`Rule`]: zero, out of range, not a multiple, two fields that disagree |
//! | [`LookupError`] | `Absent` | a key did not resolve, with the keys there are |
//! | [`DigestMismatch`] | `Mismatch` | bytes are not what was pinned |
//! | [`ValueMismatch`] | `Mismatch`; `Constraint` for a shape contract | a verification found values that differ, or a shape broke its contract (bunsen's `ShapeContract`); they are the details |
//! | [`FeatureMissing`] | `Unsupported`, blamed on the `Caller` | a request needs a cargo feature this build lacks |
//! | [`Multiple`] | one member's pair | several failures as one; the report prints each member's report under its label |
//!
//! A crate adds cause types of its own beside the code that raises them, as
//! bunsen's `SlicingError` (`bunsen::zspace`) is (see "Writing a cause type",
//! below).
//!
//! A [`ParseError`] has no category of its own, so it is not a `BunsenCause`:
//! the site says whether the text was outside data (`Malformed`) or a value
//! breaking a rule (`Constraint`, blamed on whoever supplied it), with
//! [`from_cause`](BunsenError::from_cause). `from_cause` builds an error of
//! any category from any cause, with the cause's `Display` as the message.
//! [`with_cause`](BunsenError::with_cause) attaches a cause under a message of
//! the error's own.
//!
//! [`with_message`](BunsenError::with_message) rewords an error in the
//! caller's terms, keeping its category, blame, frames, cause and location: for
//! wording that is the cause's, said for this caller. A cause the message was
//! built from stays findable and is still not printed, so the new message must
//! still say what happened. [`with_help`](BunsenError::with_help) adds advice
//! for the reader: what to set, what to run, what was probably meant. The
//! report, brief or full, prints each as a `help:` line; it is neither the
//! message nor the evidence. A cause type that knows the remedy gives it as
//! [`BunsenCause::help`] ([`FeatureMissing`]'s "rebuild with `--features
//! x`"); a Hub refusal carries what a gated repo needs; a binary adds "did you
//! mean" for an `Absent` whose [`LookupError`] has candidates, when it prints
//! the error.
//!
//! ```
//! use bunsen_errors::{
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
//! ## Wrapping a foreign error
//!
//! A foreign error is kept as the cause, never formatted into the message, so
//! [`find`](BunsenError::find) reaches it and the report prints it once, as
//! "caused by". It is sorted by what it means:
//!
//! - An `io::Error` goes through [`sys_at`] (with the path it was about) or
//!   [`sys_op`] (without one), which sort it by its `io::ErrorKind`: a missing
//!   or forbidden path is `Absent`, a timeout is `Transient`, and the rest is
//!   `Sys`. There is no `From<io::Error>`, because a bare `?` could not say
//!   which path failed.
//! - Any other foreign error goes through [`ForeignResultExt`]:
//!   [`or_category`](ForeignResultExt::or_category) states the category the
//!   failure is here and a message of the caller's own, saying what was being
//!   read or done; the foreign error's text is the cause's, not the message's.
//!   [`or_category_with`](ForeignResultExt::or_category_with) builds the
//!   message only on error. The error takes the category's default blame;
//!   `with_blame` or `blame_passed` changes it as for any error.
//! - A foreign error with no better category is [`other`](BunsenError::other),
//!   for code downstream of bunsen.
//!
//! ```
//! use bunsen_errors::{
//!     BunsenBlame,
//!     BunsenErrorCategory,
//!     BunsenResult,
//!     ForeignResultExt,
//!     ResultContext,
//! };
//!
//! fn read_port(text: &str) -> BunsenResult<u16> {
//!     text.parse::<u16>()
//!         .or_category_with(BunsenErrorCategory::Constraint, || {
//!             format!("`--port {text}` is not a port")
//!         })
//!         // The text came from a flag.
//!         .with_blame(BunsenBlame::User)
//! }
//!
//! let e = read_port("http").unwrap_err();
//! assert_eq!(e.category(), BunsenErrorCategory::Constraint);
//! assert_eq!(e.blame(), BunsenBlame::User);
//! assert_eq!(e.to_string(), "`--port http` is not a port");
//! assert!(e.find::<std::num::ParseIntError>().is_some());
//! assert!(
//!     format!("{e:#}").contains("caused by: invalid digit found in string")
//! );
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
//! use bunsen_errors::{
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
//! `DigestMismatch` from a download says "try the next mirror".
//!
//! ## Writing a cause type
//!
//! A subsystem, in bunsen or downstream, whose failures a caller may act on
//! defines its own cause type, next to the code that raises it:
//!
//! - it implements `Error` (a one-line `Display`, which becomes the message)
//!   and [`BunsenCause`], whose `category` (and `blame`, where it is not the
//!   category's default) is chosen from the value in one place, so category and
//!   cause cannot disagree, and `?` builds the error;
//! - evidence with more to say than one line is its `details`;
//! - it is public, `#[non_exhaustive]`, and named in the `# Errors` sections of
//!   the functions that return it.
//!
//! The category set is closed: a cause type is how a subsystem names failures
//! of its own. A type that implements `BunsenCause` cannot also have a `From`
//! of its own into `BunsenError`; a cause whose error is more than its pair and
//! details (one that becomes a different cause, or gains a frame) keeps a
//! hand-written `From` and does not implement the trait.
//!
//! Keep the chain intact: add context with `context`, never by formatting an
//! error into a new message, and hold the members of an aggregate as
//! `BunsenError` values in a [`Multiple`]. `find` cannot see through text.
//!
//! ## Aggregating errors
//!
//! A batch or a check that goes on past its first failure reports them all as
//! one error. [`Violations`] records each failure against its subject (a key,
//! a file, an entry), and [`into_result`](Violations::into_result) reports them
//! with [`Multiple::collect`] under a summary the caller writes: one line
//! saying what the batch could not do (`"could not fetch the shards"`), with no
//! count in it. One collapse rule applies everywhere:
//!
//! - no failure is `Ok(())`;
//! - one failure is that error itself, under a frame of its subject (unless the
//!   subject is empty) and a frame of the summary: its category, blame and
//!   cause are its own, and no `Multiple` wraps it;
//! - more are one error with a [`Multiple`] cause: its message is the summary,
//!   and its category and blame are one member's, by [`Multiple::pair`].
//!
//! So a summary reads both as the message over several failures and as a
//! frame over one. The report prints a `Multiple` as a tree: each member's
//! label, then the member's own report indented under it, its details,
//! frames, causes and help included, and a member that is itself a `Multiple`
//! nests one level further in. The one-line `Display` is the summary. An empty
//! subject is for a member whose own message names it.
//!
//! ```
//! use bunsen_errors::{
//!     BunsenError,
//!     BunsenErrorCategory,
//!     Violations,
//! };
//!
//! fn check(widths: &[(&str, usize)]) -> Result<(), BunsenError> {
//!     let mut violations = Violations::new("the layout is not valid");
//!     for (name, width) in widths {
//!         if *width == 0 {
//!             violations
//!                 .push(*name, BunsenError::constraint("the width is zero"));
//!         }
//!     }
//!     violations.into_result()
//! }
//!
//! assert!(check(&[("stem", 64)]).is_ok());
//!
//! let one = check(&[("stem", 64), ("head", 0)]).unwrap_err();
//! assert_eq!(
//!     one.to_string(),
//!     "the layout is not valid: head: the width is zero"
//! );
//!
//! let two = check(&[("stem", 0), ("head", 0)]).unwrap_err();
//! assert_eq!(two.to_string(), "the layout is not valid");
//! assert_eq!(two.category(), BunsenErrorCategory::Constraint);
//! let report = format!("{two:#}");
//! assert!(report.contains(
//!     "  | stem:\n  |   error[Constraint/Caller]: the width is zero"
//! ));
//! assert!(report.contains(
//!     "  | head:\n  |   error[Constraint/Caller]: the width is zero"
//! ));
//! ```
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
//! bunsen's `errors` module lists the pairs in bunsen.
//!
//! ```
//! use bunsen_errors::{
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
//! Two verbs carry the same split in their names. A check, `check_x`, returns
//! a [`BunsenResult`] and takes no `try_` prefix; an assertion, `assert_x` (as
//! `assert_eq!`), panics, the form a test helper takes. A fallible lookup is
//! `try_` and what it finds (`try_path`, `try_bytes`); an `expect_x` is only
//! ever a panicking twin.
//!
//! A constructor that returns a [`BunsenResult`] is `try_new`, and a builder
//! step that does is `try_with_x`; a panicking `new` / `with_x` twin is added
//! only where a caller wants one. A conversion `from_x` and a `build` keep
//! their names: a `Result` is expected of them.
//!
//! # Testing errors
//!
//! `testing` (feature `testing`) holds `ErrorMatcher`, a googletest matcher
//! that checks only the parts of an error a test cares about: the category,
//! the blame, the message, a frame, the details, the report, a typed cause,
//! the members of a `Multiple`. It replaces matching on the whole error,
//! which `BunsenError` does not support: it is `Clone`, but not `PartialEq`.
//!
//! # Features
//!
//! Without `std`, the crate is `no_std`, on `core` and `alloc`: everything
//! but the `io::Error` adapters ([`sys_at`], [`sys_op`],
//! [`io_error_category`]), [`LookupError::path`], and the backtrace a bug
//! captures.
#![doc = document_features::document_features!()]

extern crate alloc;
extern crate core;

#[cfg(feature = "testing")]
pub mod testing;

mod blame;
mod bunsen_cause;
mod bunsen_error;
mod category;
mod constraint_error;
mod digest_mismatch;
mod feature_missing;
#[cfg(feature = "std")]
mod foreign;
mod frame;
mod lookup_error;
mod multiple;
mod parse_error;
mod report;
mod result_ext;
mod value_mismatch;
mod violations;

pub use blame::*;
pub use bunsen_cause::*;
pub use bunsen_error::*;
pub use category::*;
pub use constraint_error::*;
pub use digest_mismatch::*;
pub use feature_missing::*;
#[cfg(feature = "std")]
pub use foreign::*;
pub use frame::*;
pub use lookup_error::*;
pub use multiple::*;
pub use parse_error::*;
pub use report::*;
pub use result_ext::*;
pub use value_mismatch::*;
pub use violations::*;
