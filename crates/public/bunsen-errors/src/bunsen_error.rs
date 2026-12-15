//! `BunsenError` and `BunsenResult`.

use alloc::{
    borrow::Cow,
    string::ToString,
    sync::Arc,
    vec::Vec,
};
use core::{
    error::Error,
    fmt,
    panic::Location,
};
#[cfg(feature = "std")]
use std::backtrace::Backtrace;

use crate::{
    BlameChange,
    BlameChangeMode,
    BunsenBlame,
    BunsenErrorCategory,
    Frame,
    LookupError,
    ParseError,
    Report,
};

/// The result of a fallible bunsen operation: the `try_x` half of the
/// [convention](crate#convention-try_x-and-x).
pub type BunsenResult<T> = core::result::Result<T, BunsenError>;

/// A shared, type-erased cause.
pub(crate) type DynCause = Arc<dyn Error + Send + Sync + 'static>;

/// The crate-wide error.
///
/// A `BunsenError` is a [category](BunsenErrorCategory) (what happened), a
/// [blame](BunsenBlame) (who must change), a one-line message, optional
/// multi-line [details](Self::details), the [frames](Self::frames) of context
/// it gathered on its way up, and an optional cause. The
/// [module docs](crate) say which category fits which failure, how to
/// set the blame, how to build one, and how to handle one.
///
/// - `Display` (`{}`) is one line: the frames, outermost first, then the
///   message, joined by `": "`.
/// - `{:#}`, `Debug` and [`report`](Self::report) print the full report: the
///   category and blame, the message and where it was built, the details, the
///   blame changes, each frame with its location and details, the cause chain,
///   the [help](Self::help), and, for a bug, the backtrace.
/// - `report().brief()` is the [brief report](Report::brief), for the person
///   who supplied the input: the same without the source locations, the blame
///   changes and the backtrace.
///
/// Cloning is cheap: the error is shared behind an `Arc`, and adding a frame to
/// a shared error copies only its frame list.
#[derive(Clone)]
pub struct BunsenError(Arc<Inner>);

#[derive(Clone)]
struct Inner {
    category: BunsenErrorCategory,
    blame: BunsenBlame,
    message: Cow<'static, str>,
    details: Option<Cow<'static, str>>,
    location: &'static Location<'static>,
    context: Vec<Frame>,
    cause: Option<DynCause>,
    /// The message already says what the cause says: set when the message is
    /// built from the cause, so the cause is not printed twice.
    message_is_cause: bool,
    #[cfg(feature = "std")]
    backtrace: Option<Arc<Backtrace>>,
    blame_changes: Vec<BlameChange>,
    help: Vec<Cow<'static, str>>,
}

/// Whether a pair is a bug: blame [`Caller`](BunsenBlame::Caller) or
/// [`Bunsen`](BunsenBlame::Bunsen), category not
/// [`Unsupported`](BunsenErrorCategory::Unsupported).
pub(crate) fn pair_is_bug(
    category: BunsenErrorCategory,
    blame: BunsenBlame,
) -> bool {
    matches!(blame, BunsenBlame::Caller | BunsenBlame::Bunsen)
        && category != BunsenErrorCategory::Unsupported
}

impl BunsenError {
    /// An error of `category`, at its
    /// [default blame](BunsenErrorCategory::default_blame), with a one-line
    /// `message`.
    ///
    /// The per-category constructors ([`constraint`](Self::constraint),
    /// [`refused`](Self::refused), ...) are shorthand for this.
    #[track_caller]
    pub fn new(
        category: BunsenErrorCategory,
        message: impl Into<Cow<'static, str>>,
    ) -> Self {
        Self::build(
            category,
            category.default_blame(),
            message.into(),
            None,
            false,
            Location::caller(),
        )
    }

    pub(crate) fn build(
        category: BunsenErrorCategory,
        blame: BunsenBlame,
        message: Cow<'static, str>,
        cause: Option<DynCause>,
        message_is_cause: bool,
        location: &'static Location<'static>,
    ) -> Self {
        #[cfg(feature = "std")]
        let backtrace = pair_is_bug(category, blame).then(|| Arc::new(Backtrace::capture()));
        Self(Arc::new(Inner {
            category,
            blame,
            message,
            details: None,
            location,
            context: Vec::new(),
            cause,
            message_is_cause,
            #[cfg(feature = "std")]
            backtrace,
            blame_changes: Vec::new(),
            help: Vec::new(),
        }))
    }

    /// A [`Constraint`](BunsenErrorCategory::Constraint) error, blamed on the
    /// [`Caller`](BunsenBlame::Caller): a stated rule broke.
    #[track_caller]
    pub fn constraint(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(BunsenErrorCategory::Constraint, message)
    }

    /// An [`Invariant`](BunsenErrorCategory::Invariant) error, blamed on
    /// [`Bunsen`](BunsenBlame::Bunsen): an internal assumption broke.
    #[track_caller]
    pub fn invariant(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(BunsenErrorCategory::Invariant, message)
    }

    /// A [`Refused`](BunsenErrorCategory::Refused) error, blamed on the
    /// [`User`](BunsenBlame::User): a setting forbids the operation.
    #[track_caller]
    pub fn refused(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(BunsenErrorCategory::Refused, message)
    }

    /// A [`Mismatch`](BunsenErrorCategory::Mismatch) error, blamed on the
    /// [`Resource`](BunsenBlame::Resource): a check against an expectation
    /// found a difference.
    #[track_caller]
    pub fn mismatch(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(BunsenErrorCategory::Mismatch, message)
    }

    /// An [`Absent`](BunsenErrorCategory::Absent) error from a
    /// [`LookupError`], whose `Display` is the message, blamed on the
    /// [`User`](BunsenBlame::User): a key did not resolve.
    #[track_caller]
    pub fn absent(error: LookupError) -> Self {
        Self::from_cause(BunsenErrorCategory::Absent, error)
    }

    /// A [`Transient`](BunsenErrorCategory::Transient) error, blamed on the
    /// [`Environment`](BunsenBlame::Environment): not reachable now.
    #[track_caller]
    pub fn transient(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(BunsenErrorCategory::Transient, message)
    }

    /// A [`Malformed`](BunsenErrorCategory::Malformed) error, blamed on the
    /// [`Resource`](BunsenBlame::Resource): something read from outside the
    /// program is not what was expected.
    #[track_caller]
    pub fn malformed(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(BunsenErrorCategory::Malformed, message)
    }

    /// An [`Unsupported`](BunsenErrorCategory::Unsupported) error, blamed on
    /// [`Bunsen`](BunsenBlame::Bunsen) (not a bug): a valid request this code,
    /// or this build, does not do.
    #[track_caller]
    pub fn unsupported(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(BunsenErrorCategory::Unsupported, message)
    }

    /// A [`Sys`](BunsenErrorCategory::Sys) error, blamed on the
    /// [`Environment`](BunsenBlame::Environment): the host failed.
    ///
    /// For an `io::Error`, [`sys_at`](crate::sys_at) and
    /// [`sys_op`](crate::sys_op) sort it by its `io::ErrorKind` instead.
    #[track_caller]
    pub fn sys(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(BunsenErrorCategory::Sys, message)
    }

    /// An [`Other`](BunsenErrorCategory::Other) error, with an
    /// [`Unknown`](BunsenBlame::Unknown) blame, wrapping a foreign error that
    /// has no better category; its `Display` is the message.
    ///
    /// Shaped for `map_err`: `result.map_err(BunsenError::other)`. It is for
    /// code downstream of bunsen; bunsen's own `clippy.toml` disallows it,
    /// so that every error bunsen raises has a category. Code that can state
    /// the category uses
    /// [`ForeignResultExt::or_category`](crate::ForeignResultExt::or_category).
    #[track_caller]
    pub fn other<E>(error: E) -> Self
    where
        E: Error + Send + Sync + 'static,
    {
        Self::from_cause(BunsenErrorCategory::Other, error)
    }

    /// An error of `category`, at its default blame, built from `cause`: the
    /// cause's `Display` is the message.
    ///
    /// For a cause that does not choose its own category: a
    /// [`BunsenCause`](crate::BunsenCause) converts with `From`
    /// instead.
    ///
    /// The cause stays reachable with [`find`](Self::find). Since the
    /// message already says what the cause says,
    /// [`source`](Error::source) skips the cause and returns the cause's own
    /// source, and the report prints the cause's text once.
    #[track_caller]
    pub fn from_cause<E>(
        category: BunsenErrorCategory,
        cause: E,
    ) -> Self
    where
        E: Error + Send + Sync + 'static,
    {
        Self::from_cause_blamed(category, category.default_blame(), cause)
    }

    /// An error of `category` and `blame`, built from `cause`: the cause's
    /// `Display` is the message.
    ///
    /// As [`from_cause`](Self::from_cause), at a stated blame: for a site
    /// that knows who must change when the error is built.
    /// `from_cause(category, cause).with_blame(blame)` reaches the same pair,
    /// but the report then lists a blame change; this builds the error at
    /// `blame`, as `From` does for a [`BunsenCause`](crate::BunsenCause)
    /// whose [`blame`](crate::BunsenCause::blame) is not its category's
    /// default.
    ///
    /// ```
    /// use bunsen_errors::{
    ///     BunsenBlame,
    ///     BunsenError,
    ///     BunsenErrorCategory,
    ///     LookupError,
    /// };
    ///
    /// // A key the code built itself: the miss is the caller's.
    /// let e = BunsenError::from_cause_blamed(
    ///     BunsenErrorCategory::Absent,
    ///     BunsenBlame::Caller,
    ///     LookupError::missing("slot", "encoder"),
    /// );
    /// assert_eq!(e.blame(), BunsenBlame::Caller);
    /// assert!(e.is_bug());
    /// assert!(!format!("{e:#}").contains("blame User -> Caller"));
    /// ```
    #[track_caller]
    pub fn from_cause_blamed<E>(
        category: BunsenErrorCategory,
        blame: BunsenBlame,
        cause: E,
    ) -> Self
    where
        E: Error + Send + Sync + 'static,
    {
        let message = cause.to_string();
        Self::build(
            category,
            blame,
            message.into(),
            Some(Arc::new(cause)),
            true,
            Location::caller(),
        )
    }

    /// Attaches `cause`, replacing any cause the error had.
    ///
    /// The message stays the error's own, so the report prints the cause
    /// under it as "caused by".
    pub fn with_cause<E>(
        mut self,
        cause: E,
    ) -> Self
    where
        E: Error + Send + Sync + 'static,
    {
        let inner = self.inner_mut();
        inner.cause = Some(Arc::new(cause));
        inner.message_is_cause = false;
        self
    }

    /// The error with its cause edited by `f`, when the cause is a `C`;
    /// otherwise the error as it is.
    ///
    /// `f` edits a copy of the cause, which replaces it. A message built
    /// from the cause is built again from the edit. The category, blame,
    /// details, frames, blame changes, help and location are kept.
    ///
    /// For a layer that knows more about a typed cause than the site that
    /// raised it: a catalog that places a problem in the file and entry it
    /// read, a table that adds the names it holds. Rebuilding the error from
    /// an edited cause would lose its frames and history; this keeps them.
    /// Only the error's own cause is edited, not a cause under it, nor the
    /// members of a [`Multiple`](crate::Multiple) (a `map_cause` on the
    /// `Multiple` reaches those).
    ///
    /// ```
    /// use bunsen_errors::{
    ///     BunsenError,
    ///     LookupError,
    ///     ResultContext,
    /// };
    ///
    /// let e = BunsenError::absent(LookupError::missing("shard set", "large"))
    ///     .context("loading the corpus");
    ///
    /// // The table the lookup missed in names its entries.
    /// let e = e.map_cause(|lookup: &mut LookupError| {
    ///     lookup.candidates = vec!["tiny".into(), "small".into()];
    /// });
    /// assert_eq!(
    ///     e.to_string(),
    ///     "loading the corpus: no shard set \"large\"; there are: tiny, small"
    /// );
    /// assert_eq!(e.find::<LookupError>().unwrap().candidates.len(), 2);
    /// ```
    pub fn map_cause<C>(
        mut self,
        f: impl FnOnce(&mut C),
    ) -> Self
    where
        C: Error + Clone + Send + Sync + 'static,
    {
        let Some(cause) = self.0.cause.as_deref().and_then(|c| c.downcast_ref::<C>()) else {
            return self;
        };
        let mut cause = cause.clone();
        f(&mut cause);
        let inner = self.inner_mut();
        if inner.message_is_cause {
            inner.message = cause.to_string().into();
        }
        inner.cause = Some(Arc::new(cause));
        self
    }

    /// Replaces the message, keeping everything else: the category, blame,
    /// details, frames, blame changes, help, location and cause.
    ///
    /// For wording an error in the caller's terms. A cause the message was
    /// built from (see [`from_cause`](Self::from_cause)) stays findable with
    /// [`find`](Self::find), and is still not printed: the new message takes
    /// its place, so it must still say what happened. A cause under a message
    /// of the error's own (see [`with_cause`](Self::with_cause)) still prints
    /// as "caused by".
    pub fn with_message(
        mut self,
        message: impl Into<Cow<'static, str>>,
    ) -> Self {
        self.inner_mut().message = message.into();
        self
    }

    /// Adds a line of advice for the reader: what to do about the error.
    ///
    /// The report prints each as a `help:` line; the one-line `Display` does
    /// not. Advice is not evidence ([`with_details`](Self::with_details)) or
    /// context ([`context`](Self::context)): it is what the reader can change.
    pub fn with_help(
        mut self,
        help: impl Into<Cow<'static, str>>,
    ) -> Self {
        self.inner_mut().help.push(help.into());
        self
    }

    /// Sets the multi-line details, which only the report prints.
    pub fn with_details(
        mut self,
        details: impl Into<Cow<'static, str>>,
    ) -> Self {
        self.inner_mut().details = Some(details.into());
        self
    }

    /// Adds a frame of context: what the code was doing.
    ///
    /// [`ResultContext::context`](crate::ResultContext::context) is
    /// the form for a `BunsenResult`.
    #[track_caller]
    pub fn context(
        mut self,
        frame: impl fmt::Display,
    ) -> Self {
        let frame = Frame::new(frame.to_string().into(), None, Location::caller());
        self.inner_mut().context.push(frame);
        self
    }

    /// Adds a frame of context that carries multi-line details.
    #[track_caller]
    pub fn context_details(
        mut self,
        frame: impl fmt::Display,
        details: impl fmt::Display,
    ) -> Self {
        let frame = Frame::new(
            frame.to_string().into(),
            Some(details.to_string().into()),
            Location::caller(),
        );
        self.inner_mut().context.push(frame);
        self
    }

    /// Sets the blame to `blame` outright: a site that knows who must change.
    ///
    /// The change is recorded, with this call's location, as `(set)` in the
    /// report; setting the blame the error already has records nothing. On an
    /// error with a [`Multiple`](crate::Multiple) cause, only the
    /// aggregate's own blame changes; its members keep theirs.
    #[track_caller]
    pub fn with_blame(
        self,
        blame: BunsenBlame,
    ) -> Self {
        self.change_blame(blame, BlameChangeMode::Set, Location::caller())
    }

    /// The boundary move: the value this code passed came from `blame`.
    ///
    /// Changes only a [`Caller`](BunsenBlame::Caller) or
    /// [`Unknown`](BunsenBlame::Unknown) blame, never
    /// [`Bunsen`](BunsenBlame::Bunsen), [`User`](BunsenBlame::User),
    /// [`Resource`](BunsenBlame::Resource) or
    /// [`Environment`](BunsenBlame::Environment), so a boundary cannot relabel
    /// bunsen's own bugs, or a failure of the world, as its input's fault.
    /// The change is recorded, with this call's location, as `(passed)` in the
    /// report. On an error with a [`Multiple`](crate::Multiple) cause,
    /// only the aggregate's own blame changes; its members keep theirs.
    #[track_caller]
    pub fn blame_passed(
        self,
        blame: BunsenBlame,
    ) -> Self {
        match self.blame() {
            BunsenBlame::Caller | BunsenBlame::Unknown => {
                self.change_blame(blame, BlameChangeMode::Passed, Location::caller())
            }
            _ => self,
        }
    }

    fn change_blame(
        mut self,
        to: BunsenBlame,
        mode: BlameChangeMode,
        location: &'static Location<'static>,
    ) -> Self {
        if self.blame() == to {
            return self;
        }
        let inner = self.inner_mut();
        inner
            .blame_changes
            .push(BlameChange::new(inner.blame, to, mode, location));
        inner.blame = to;
        #[cfg(feature = "std")]
        if pair_is_bug(inner.category, to) && inner.backtrace.is_none() {
            inner.backtrace = Some(Arc::new(Backtrace::capture()));
        }
        self
    }

    fn inner_mut(&mut self) -> &mut Inner {
        Arc::make_mut(&mut self.0)
    }

    /// The category: what happened.
    pub fn category(&self) -> BunsenErrorCategory {
        self.0.category
    }

    /// The blame: who must change.
    pub fn blame(&self) -> BunsenBlame {
        self.0.blame
    }

    /// Whether the error is a programming bug: blame
    /// [`Caller`](BunsenBlame::Caller) or [`Bunsen`](BunsenBlame::Bunsen),
    /// and category not [`Unsupported`](BunsenErrorCategory::Unsupported).
    /// A generic consumer escalates a bug, or panics on it.
    pub fn is_bug(&self) -> bool {
        pair_is_bug(self.category(), self.blame())
    }

    /// Whether a generic consumer should retry: true only for
    /// [`Transient`](BunsenErrorCategory::Transient).
    pub fn is_retryable(&self) -> bool {
        self.category() == BunsenErrorCategory::Transient
    }

    /// Whether a generic consumer should fall back to another source or
    /// path: true for [`Absent`](BunsenErrorCategory::Absent) and
    /// [`Unsupported`](BunsenErrorCategory::Unsupported).
    pub fn is_fallback(&self) -> bool {
        matches!(
            self.category(),
            BunsenErrorCategory::Absent | BunsenErrorCategory::Unsupported
        )
    }

    /// The process exit code for the error, sysexits-style; the first row that
    /// matches decides:
    ///
    /// | Error | Code |
    /// |-------|------|
    /// | a [bug](Self::is_bug) | 70 (`EX_SOFTWARE`) |
    /// | `Constraint` blamed on the `User` | 64 (`EX_USAGE`) |
    /// | `Refused` | 78 (`EX_CONFIG`) |
    /// | `Absent` | 66 (`EX_NOINPUT`) |
    /// | `Malformed`, `Mismatch`, any other `Constraint` | 65 (`EX_DATAERR`) |
    /// | `Unsupported` | 69 (`EX_UNAVAILABLE`) |
    /// | `Transient` | 75 (`EX_TEMPFAIL`) |
    /// | `Sys` | 71 (`EX_OSERR`) |
    /// | `Other` | 70 (`EX_SOFTWARE`) |
    pub fn exit_code(&self) -> u8 {
        use BunsenErrorCategory as C;
        if self.is_bug() {
            return 70;
        }
        match self.category() {
            C::Constraint if self.blame() == BunsenBlame::User => 64,
            C::Refused => 78,
            C::Absent => 66,
            C::Malformed | C::Mismatch | C::Constraint => 65,
            C::Unsupported => 69,
            C::Transient => 75,
            C::Sys => 71,
            C::Invariant | C::Other => 70,
        }
    }

    /// The one-line message, without the frames.
    pub fn message(&self) -> &str {
        &self.0.message
    }

    /// The multi-line details, if any.
    pub fn details(&self) -> Option<&str> {
        self.0.details.as_deref()
    }

    /// Where the error was built.
    pub fn location(&self) -> &'static Location<'static> {
        self.0.location
    }

    /// The frames of context, innermost first.
    pub fn frames(&self) -> &[Frame] {
        &self.0.context
    }

    /// The lines of advice, in the order they were added.
    pub fn help(&self) -> &[Cow<'static, str>] {
        &self.0.help
    }

    /// The changes of the blame, oldest first.
    pub fn blame_changes(&self) -> &[BlameChange] {
        &self.0.blame_changes
    }

    /// The cause, if any.
    pub fn cause(&self) -> Option<&(dyn Error + Send + Sync + 'static)> {
        self.0.cause.as_deref()
    }

    /// The backtrace captured when the error became a
    /// [bug](Self::is_bug), if any. The report prints it only while the error
    /// is a bug. Whether it holds
    /// frames depends on `RUST_BACKTRACE`.
    #[cfg(feature = "std")]
    pub fn backtrace(&self) -> Option<&Backtrace> {
        self.0.backtrace.as_deref()
    }

    /// The first error of type `E` in the cause chain: the cause, then the
    /// cause's source, and so on.
    ///
    /// This is the way to reach a typed cause. It starts at the stored cause,
    /// so it finds a cause whose `Display` is the message (see
    /// [`from_cause`](Self::from_cause)), which [`source`](Error::source)
    /// skips. For the same reason it steps from a [`ParseError`] to the
    /// parser's error it holds, which the parse error's `source` skips when
    /// its `Display` prints that error's text. A downcast through the standard
    /// source chain, such as `anyhow::Error::downcast_ref`, sees neither.
    ///
    /// `find` matches on type identity: a cause type from a second,
    /// semver-incompatible copy of bunsen in the same build is a different
    /// type.
    pub fn find<E>(&self) -> Option<&E>
    where
        E: Error + 'static,
    {
        let mut current: Option<&(dyn Error + 'static)> =
            self.0.cause.as_deref().map(|c| c as &(dyn Error + 'static));
        while let Some(error) = current {
            if let Some(found) = error.downcast_ref::<E>() {
                return Some(found);
            }
            current = next_link(error);
        }
        None
    }

    /// The full report, for printing: the category and blame, the message and
    /// where it was built, the details, the blame changes, the frames, the
    /// cause chain, the help, and, for a bug, the backtrace.
    ///
    /// `{:#}` and `Debug` print the same; [`brief`](Report::brief) is the
    /// form without the source locations, the blame changes and the
    /// backtrace.
    pub fn report(&self) -> Report<'_> {
        Report::new(self)
    }
}

/// The link after `error` in a cause chain, as [`BunsenError::find`] walks
/// it: a [`ParseError`]'s stored source, which its `source()` skips when its
/// `Display` prints the source's text; otherwise `error.source()`.
fn next_link<'a>(error: &'a (dyn Error + 'static)) -> Option<&'a (dyn Error + 'static)> {
    match error.downcast_ref::<ParseError>() {
        Some(parse) => parse
            .source
            .as_deref()
            .map(|source| source as &(dyn Error + 'static)),
        None => error.source(),
    }
}

impl Error for BunsenError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        let cause = self.0.cause.as_deref()?;
        if self.0.message_is_cause {
            cause.source()
        } else {
            Some(cause)
        }
    }
}

impl fmt::Display for BunsenError {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        if f.alternate() {
            return fmt::Display::fmt(&self.report(), f);
        }
        for frame in self.0.context.iter().rev() {
            write!(f, "{}: ", frame.message())?;
        }
        f.write_str(&self.0.message)
    }
}

impl fmt::Debug for BunsenError {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        fmt::Display::fmt(&self.report(), f)
    }
}

#[cfg(test)]
mod tests {
    use alloc::format;
    use std::io;

    use super::*;
    use crate::{
        LookupProblem,
        ResultContext,
    };

    /// `Display` prints the context frames outermost first, then the message;
    /// `frames()` lists them innermost first.
    #[test]
    fn test_display_is_frames_then_message() {
        let e = BunsenError::refused("downloads are off")
            .context("fetching shard 3")
            .context("loading set \"large\"");
        assert_eq!(e.category(), BunsenErrorCategory::Refused);
        assert_eq!(e.blame(), BunsenBlame::User);
        assert_eq!(e.message(), "downloads are off");
        assert_eq!(
            e.to_string(),
            "loading set \"large\": fetching shard 3: downloads are off"
        );
        assert_eq!(e.frames().len(), 2);
        assert_eq!(e.frames()[0].message(), "fetching shard 3");
    }

    /// A constructor records its caller's file and line as the error's
    /// location.
    #[test]
    fn test_location_is_the_caller() {
        let line = line!() + 1;
        let e = BunsenError::constraint("x");
        assert_eq!(e.location().line(), line);
        assert!(e.location().file().ends_with("bunsen_error.rs"));
    }

    /// Each per-category constructor builds its category at its default
    /// blame, as `new` does.
    #[test]
    #[allow(clippy::disallowed_methods, reason = "the bail-out's own test")]
    fn test_constructors_take_the_default_blame() {
        use BunsenErrorCategory as C;
        let io = || io::Error::other("x");
        for (e, category) in [
            (BunsenError::constraint("x"), C::Constraint),
            (BunsenError::invariant("x"), C::Invariant),
            (BunsenError::refused("x"), C::Refused),
            (BunsenError::mismatch("x"), C::Mismatch),
            (
                BunsenError::absent(LookupError::missing("column", "x")),
                C::Absent,
            ),
            (BunsenError::transient("x"), C::Transient),
            (BunsenError::malformed("x"), C::Malformed),
            (BunsenError::unsupported("x"), C::Unsupported),
            (BunsenError::sys("x"), C::Sys),
            (BunsenError::other(io()), C::Other),
            (BunsenError::new(C::Mismatch, "x"), C::Mismatch),
        ] {
            assert_eq!(e.category(), category);
            assert_eq!(e.blame(), category.default_blame(), "{category}");
        }
    }

    /// A bug is a `Caller` or `Bunsen` blame on any category but
    /// `Unsupported`; only `Transient` retries; `Absent` and `Unsupported`
    /// fall back.
    #[test]
    fn test_predicates() {
        assert!(BunsenError::constraint("x").is_bug());
        assert!(BunsenError::invariant("x").is_bug());
        assert!(!BunsenError::unsupported("x").is_bug());
        assert!(!BunsenError::refused("x").is_bug());
        assert!(
            !BunsenError::constraint("x")
                .with_blame(BunsenBlame::User)
                .is_bug()
        );
        assert!(
            BunsenError::malformed("x")
                .with_blame(BunsenBlame::Caller)
                .is_bug()
        );

        assert!(BunsenError::transient("x").is_retryable());
        assert!(!BunsenError::sys("x").is_retryable());

        let absent = BunsenError::absent(LookupError::missing("column", "x"));
        assert!(absent.is_fallback());
        assert!(BunsenError::unsupported("x").is_fallback());
        assert!(!BunsenError::malformed("x").is_fallback());
    }

    /// `exit_code` follows its table, first match.
    #[test]
    #[allow(clippy::disallowed_methods, reason = "the bail-out's own test")]
    fn test_exit_code() {
        let user = BunsenBlame::User;
        for (e, code) in [
            (BunsenError::constraint("x"), 70),
            (BunsenError::invariant("x"), 70),
            (BunsenError::constraint("x").with_blame(user), 64),
            (BunsenError::refused("x"), 78),
            (BunsenError::absent(LookupError::missing("column", "x")), 66),
            (BunsenError::malformed("x"), 65),
            (BunsenError::mismatch("x"), 65),
            (
                BunsenError::constraint("x").with_blame(BunsenBlame::Resource),
                65,
            ),
            (BunsenError::unsupported("x"), 69),
            (BunsenError::transient("x"), 75),
            (BunsenError::sys("x"), 71),
            (BunsenError::other(io::Error::other("x")), 70),
        ] {
            assert_eq!(e.exit_code(), code, "{e:#}");
        }
    }

    /// `from_cause` takes the cause's text as the message, so the cause is
    /// findable but not a `source()`, and the alternate report prints its text
    /// once.
    #[test]
    fn test_from_cause_prints_the_cause_once() {
        let io = io::Error::new(io::ErrorKind::Other, "disk on fire");
        let e = BunsenError::from_cause(BunsenErrorCategory::Sys, io);
        assert_eq!(e.to_string(), "disk on fire");
        assert!(e.0.message_is_cause);
        assert!(e.source().is_none());
        assert!(e.find::<io::Error>().is_some());

        let report = format!("{e:#}");
        assert_eq!(report.matches("disk on fire").count(), 1, "{report}");
    }

    /// `with_cause` keeps the message and attaches the cause as the `source()`,
    /// printed as `caused by:` in the alternate report.
    #[test]
    fn test_with_cause_is_caused_by() {
        let io = io::Error::new(io::ErrorKind::Other, "disk on fire");
        let e = BunsenError::sys("writing the cache").with_cause(io);
        assert_eq!(e.to_string(), "writing the cache");
        assert!(!e.0.message_is_cause);
        assert!(e.source().is_some());
        let report = format!("{e:#}");
        assert!(report.contains("caused by: disk on fire"), "{report}");
    }

    /// `with_message` rewords the error and keeps the rest: on an error built
    /// from its cause, the cause stays findable and is still not printed; the
    /// category, blame, blame changes, frames, details and location stay.
    #[test]
    fn test_with_message_keeps_the_cause_quiet() {
        let e = BunsenError::absent(LookupError::missing("column", "x"))
            .with_blame(BunsenBlame::Caller)
            .with_details("columns: a, b")
            .context("reading the table");
        let location = e.location();
        let e = e.with_message("the table has no column `x`");
        assert_eq!(e.message(), "the table has no column `x`");
        assert_eq!(
            e.to_string(),
            "reading the table: the table has no column `x`"
        );
        assert_eq!(e.category(), BunsenErrorCategory::Absent);
        assert_eq!(e.blame(), BunsenBlame::Caller);
        assert_eq!(e.blame_changes().len(), 1);
        assert_eq!(e.frames().len(), 1);
        assert_eq!(e.details(), Some("columns: a, b"));
        assert_eq!(e.location(), location);
        assert_eq!(e.find::<LookupError>().unwrap().key, "x");
        assert!(e.source().is_none());
        let report = format!("{e:#}");
        assert!(!report.contains("caused by"), "{report}");

        // A cause under a message of the error's own still prints.
        let e = BunsenError::sys("writing the cache")
            .with_cause(io::Error::other("disk on fire"))
            .with_message("writing the converted weights");
        assert!(e.find::<io::Error>().is_some());
        let report = format!("{e:#}");
        assert!(report.contains("caused by: disk on fire"), "{report}");
    }

    /// `with_help` adds advice in order; it is not in the one-line `Display`,
    /// and a reword keeps it.
    #[test]
    fn test_with_help() {
        let e = BunsenError::refused("downloads are off")
            .with_help("set BUNSEN_DOWNLOADS=1")
            .with_help("or fetch the files first")
            .with_message("the model is not cached");
        assert_eq!(
            e.help(),
            ["set BUNSEN_DOWNLOADS=1", "or fetch the files first"]
        );
        assert_eq!(e.to_string(), "the model is not cached");
        assert!(BunsenError::refused("x").help().is_empty());
    }

    /// `find` reaches through the payload and its sources: a `LookupError` and
    /// the `io::Error` beneath it.
    #[test]
    fn test_find_walks_the_chain() {
        let io = io::Error::new(io::ErrorKind::NotFound, "no such file");
        let lookup = LookupError::path("/x/y", LookupProblem::Missing).with_source(io);
        let e = BunsenError::absent(lookup).context("reading the vocab");
        assert_eq!(e.category(), BunsenErrorCategory::Absent);
        assert_eq!(
            e.find::<LookupError>().unwrap().problem,
            LookupProblem::Missing
        );
        assert_eq!(
            e.find::<io::Error>().unwrap().kind(),
            io::ErrorKind::NotFound
        );
    }

    /// `map_cause` edits a cause of its type in place: a message built from
    /// the cause follows the edit, and the category, blame, frames, blame
    /// changes and location stay. A cause of another type is left alone.
    #[test]
    fn test_map_cause_keeps_the_history() {
        let e = BunsenError::absent(LookupError::missing("column", "x"))
            .with_blame(BunsenBlame::Caller)
            .context("reading the table");
        let location = e.location();
        let e = e.map_cause(|lookup: &mut LookupError| lookup.key = "y".into());
        assert_eq!(e.message(), LookupError::missing("column", "y").to_string());
        assert_eq!(e.find::<LookupError>().unwrap().key, "y");
        assert_eq!(e.category(), BunsenErrorCategory::Absent);
        assert_eq!(e.blame(), BunsenBlame::Caller);
        assert_eq!(e.blame_changes().len(), 1);
        assert_eq!(e.frames().len(), 1);
        assert_eq!(e.location(), location);

        let e = BunsenError::sys("writing the cache")
            .with_cause(io::Error::other("disk on fire"))
            .map_cause(|lookup: &mut LookupError| lookup.key = "y".into());
        assert_eq!(e.message(), "writing the cache");
        assert!(e.find::<io::Error>().is_some());
    }

    /// `with_blame` sets any blame and records each change; `blame_passed`
    /// changes only a `Caller` or `Unknown` blame. Neither changes the
    /// category, and a change that makes a bug captures a backtrace.
    #[test]
    fn test_blame_changes() {
        let e = BunsenError::absent(LookupError::missing("column", "x"));
        let e = e.blame_passed(BunsenBlame::Resource);
        assert_eq!(e.blame(), BunsenBlame::User);
        assert!(e.blame_changes().is_empty());
        assert!(e.backtrace().is_none());

        let e = e.with_blame(BunsenBlame::Caller);
        assert_eq!(e.category(), BunsenErrorCategory::Absent);
        assert_eq!(e.blame(), BunsenBlame::Caller);
        assert_eq!(e.blame_changes().len(), 1);
        assert_eq!(e.blame_changes()[0].from(), BunsenBlame::User);
        assert_eq!(e.blame_changes()[0].mode(), BlameChangeMode::Set);
        assert!(e.backtrace().is_some());

        let e = e.blame_passed(BunsenBlame::User);
        assert_eq!(e.blame(), BunsenBlame::User);
        assert_eq!(e.blame_changes().len(), 2);
        assert_eq!(e.blame_changes()[1].mode(), BlameChangeMode::Passed);

        // `blame_passed` never relabels bunsen's own bugs.
        let invariant = BunsenError::invariant("x").blame_passed(BunsenBlame::User);
        assert_eq!(invariant.blame(), BunsenBlame::Bunsen);
        assert!(invariant.blame_changes().is_empty());

        // Setting the blame the error already has records nothing.
        let same = BunsenError::constraint("x").with_blame(BunsenBlame::Caller);
        assert!(same.blame_changes().is_empty());
    }

    /// Adding context to a clone leaves the original's frames as they were.
    #[test]
    fn test_clone_then_context_does_not_touch_the_original() {
        let a = BunsenError::transient("timed out");
        let b = a.clone().context("pumping");
        assert!(a.frames().is_empty());
        assert_eq!(b.frames().len(), 1);
    }

    /// `ResultContext` on an `Err` adds frames, with details, and passes the
    /// blame.
    #[test]
    fn test_result_context() {
        let r: BunsenResult<()> = Err(BunsenError::constraint("stride is zero"));
        let e = r
            .context("building conv")
            .context_details(|| ("block 3", "stride: 0\nkernel: 3"))
            .blame_passed(BunsenBlame::User)
            .unwrap_err();
        assert_eq!(e.category(), BunsenErrorCategory::Constraint);
        assert_eq!(e.blame(), BunsenBlame::User);
        assert_eq!(e.to_string(), "block 3: building conv: stride is zero");
        assert_eq!(e.frames()[1].details(), Some("stride: 0\nkernel: 3"));
    }

    /// `BunsenError` is `Error + Send + Sync + Clone + 'static`.
    #[test]
    fn test_error_bounds() {
        fn assert_bounds<T: Error + Send + Sync + Clone + 'static>() {}
        assert_bounds::<BunsenError>();
    }
}
