//! `ErrorMatcher`: a fluent googletest matcher on `BunsenError`.

use alloc::{
    boxed::Box,
    format,
    string::{
        String,
        ToString,
    },
    vec::Vec,
};
use core::{
    any::type_name,
    error::Error,
    fmt::{
        self,
        Debug,
    },
    marker::PhantomData,
};

use googletest::{
    description::Description,
    matcher::{
        Matcher,
        MatcherBase,
        MatcherResult,
    },
    matchers::err,
    verify_that,
};

use super::{
    predicate,
    text,
    value,
};
use crate::errors::{
    BunsenError,
    BunsenErrorKind,
    BunsenResult,
    ConstraintError,
    Multiple,
};

/// A boxed googletest [`Matcher`] on `&T`, for any borrow of `T`: a clause
/// borrows from the error only while it runs.
///
/// Not `Send` or `Sync`: googletest's string matchers hold a
/// `Box<dyn Matcher<usize>>`.
type BoxMatcher<T> = Box<dyn for<'a> Matcher<&'a T>>;

/// A matcher on a [`BunsenError`], built fluently from clauses: the kind, the
/// message, the one-line `Display`, a frame, the details, a typed cause, the
/// members of a [`Multiple`].
///
/// It is a googletest [`Matcher`] on `&BunsenError`, so it goes straight into
/// `assert_that!` and `expect_that!`, and under `err(..)` for a result. Every
/// clause must match; a failure explains each clause that missed.
///
/// ```
/// use bunsen::errors::{
///     BunsenError,
///     BunsenErrorKind,
///     ResultContext,
///     testing::ErrorMatcher,
/// };
/// use googletest::prelude::*;
///
/// let e =
///     BunsenError::policy("downloads are off").context("fetching \"large\"");
///
/// assert_that!(
///     e,
///     ErrorMatcher::kind(BunsenErrorKind::Policy)
///         .message_eq("downloads are off")
///         .display_contains("fetching \"large\": ")
/// );
///
/// let r: Result<(), BunsenError> = Err(e.clone());
/// assert_that!(r, err(ErrorMatcher::policy()));
///
/// let miss = ErrorMatcher::kind(BunsenErrorKind::Lookup)
///     .check(&e)
///     .unwrap_err();
/// assert!(miss.to_string().contains("kind was Policy"));
/// ```
#[derive(Default)]
pub struct ErrorMatcher {
    clauses: Vec<BoxMatcher<BunsenError>>,
}

impl ErrorMatcher {
    /// A matcher with no clauses, which matches any error.
    pub fn new() -> Self {
        Self::default()
    }

    /// A matcher for errors of `kind`: `new().with_kind(kind)`.
    pub fn kind(kind: BunsenErrorKind) -> Self {
        Self::new().with_kind(kind)
    }

    /// A matcher for [`Illegal`](BunsenErrorKind::Illegal) errors, as
    /// [`BunsenError::illegal`] makes them.
    pub fn illegal() -> Self {
        Self::kind(BunsenErrorKind::Illegal)
    }

    /// A matcher for [`Internal`](BunsenErrorKind::Internal) errors.
    pub fn internal() -> Self {
        Self::kind(BunsenErrorKind::Internal)
    }

    /// A matcher for [`Policy`](BunsenErrorKind::Policy) errors.
    pub fn policy() -> Self {
        Self::kind(BunsenErrorKind::Policy)
    }

    /// A matcher for [`Lookup`](BunsenErrorKind::Lookup) errors.
    pub fn lookup() -> Self {
        Self::kind(BunsenErrorKind::Lookup)
    }

    /// A matcher for [`Unavailable`](BunsenErrorKind::Unavailable) errors.
    pub fn unavailable() -> Self {
        Self::kind(BunsenErrorKind::Unavailable)
    }

    /// A matcher for [`InvalidResource`](BunsenErrorKind::InvalidResource)
    /// errors.
    pub fn invalid_resource() -> Self {
        Self::kind(BunsenErrorKind::InvalidResource)
    }

    /// A matcher for [`Unsupported`](BunsenErrorKind::Unsupported) errors.
    pub fn unsupported() -> Self {
        Self::kind(BunsenErrorKind::Unsupported)
    }

    fn clause(
        mut self,
        clause: impl for<'a> Matcher<&'a BunsenError> + 'static,
    ) -> Self {
        self.clauses.push(Box::new(clause));
        self
    }

    /// The kind is `kind`.
    pub fn with_kind(
        self,
        kind: BunsenErrorKind,
    ) -> Self {
        self.with_kind_matching(value::eq(kind))
    }

    /// The kind matches `matcher`, such as
    /// [`value::one_of`](crate::errors::testing::value::one_of).
    pub fn with_kind_matching(
        self,
        matcher: impl Matcher<BunsenErrorKind> + 'static,
    ) -> Self {
        self.clause(KindClause(Box::new(matcher)))
    }

    /// The message, without the frames, matches `matcher`.
    pub fn message(
        self,
        matcher: impl for<'a> Matcher<&'a str> + 'static,
    ) -> Self {
        self.clause(TextClause {
            part: Part::Message,
            matcher: Box::new(matcher),
        })
    }

    /// The message contains `text`.
    pub fn message_contains(
        self,
        text: &str,
    ) -> Self {
        self.message(text::contains(text))
    }

    /// The message is `text`.
    pub fn message_eq(
        self,
        text: &str,
    ) -> Self {
        self.message(text::eq(text))
    }

    /// The one-line `Display`, frames included, matches `matcher`.
    pub fn display(
        self,
        matcher: impl for<'a> Matcher<&'a str> + 'static,
    ) -> Self {
        self.clause(TextClause {
            part: Part::Display,
            matcher: Box::new(matcher),
        })
    }

    /// The one-line `Display` contains `text`.
    pub fn display_contains(
        self,
        text: &str,
    ) -> Self {
        self.display(text::contains(text))
    }

    /// The details match `matcher`; an error without details does not match.
    pub fn details(
        self,
        matcher: impl for<'a> Matcher<&'a str> + 'static,
    ) -> Self {
        self.clause(TextClause {
            part: Part::Details,
            matcher: Box::new(matcher),
        })
    }

    /// The details contain `text`.
    pub fn details_contains(
        self,
        text: &str,
    ) -> Self {
        self.details(text::contains(text))
    }

    /// Some frame's message matches `matcher`.
    pub fn frame(
        self,
        matcher: impl for<'a> Matcher<&'a str> + 'static,
    ) -> Self {
        self.clause(FrameClause {
            details: false,
            matcher: Box::new(matcher),
        })
    }

    /// Some frame's message contains `text`.
    pub fn frame_contains(
        self,
        text: &str,
    ) -> Self {
        self.frame(text::contains(text))
    }

    /// Some frame's details contain `text`.
    pub fn frame_details_contains(
        self,
        text: &str,
    ) -> Self {
        self.clause(FrameClause {
            details: true,
            matcher: Box::new(text::contains(text)),
        })
    }

    /// The cause chain holds an error of type `T` (see
    /// [`BunsenError::find`]).
    pub fn has_cause<T>(self) -> Self
    where
        T: Error + 'static,
    {
        self.clause(CauseClause::<T> {
            matcher: None,
            _t: PhantomData,
        })
    }

    /// The cause chain holds an error of type `T` that matches `matcher`: a
    /// googletest matcher on `&T`, such as `matches_pattern!` or
    /// [`predicate`](crate::errors::testing::predicate).
    pub fn cause<T>(
        self,
        matcher: impl for<'a> Matcher<&'a T> + 'static,
    ) -> Self
    where
        T: Error + 'static,
    {
        self.clause(CauseClause::<T> {
            matcher: Some(Box::new(matcher)),
            _t: PhantomData,
        })
    }

    /// The cause chain holds a [`ConstraintError`] on `owner`'s `field`: the
    /// rule a refusal broke, matched by where it is rather than by message
    /// text.
    pub fn constraint(
        self,
        owner: &'static str,
        field: &'static str,
    ) -> Self {
        self.cause(predicate(
            format!("a constraint on {owner}.{field}"),
            move |e: &ConstraintError| e.owner == owner && e.field == field,
        ))
    }

    /// The cause chain holds a [`Multiple`] with a member that matches
    /// `matcher`.
    pub fn any_member(
        self,
        matcher: ErrorMatcher,
    ) -> Self {
        self.clause(MemberClause {
            index: None,
            matcher,
        })
    }

    /// The cause chain holds a [`Multiple`] whose member `index` matches
    /// `matcher`.
    pub fn member(
        self,
        index: usize,
        matcher: ErrorMatcher,
    ) -> Self {
        self.clause(MemberClause {
            index: Some(index),
            matcher,
        })
    }

    /// Runs every clause on `error`.
    ///
    /// # Errors
    /// An [`ErrorMismatch`] listing every clause that missed.
    pub fn check(
        &self,
        error: &BunsenError,
    ) -> Result<(), ErrorMismatch> {
        let misses: Vec<String> = self
            .clauses
            .iter()
            .filter(|c| c.matches(error).is_no_match())
            .map(|c| c.explain_match(error).to_string())
            .collect();
        if misses.is_empty() {
            Ok(())
        } else {
            Err(ErrorMismatch {
                expected: self.to_string(),
                misses,
                actual: format!("{error:#}"),
            })
        }
    }

    /// Panics, at the caller, unless `error` matches: `assert_that!(error,
    /// self)`.
    #[track_caller]
    pub fn assert(
        &self,
        error: &BunsenError,
    ) {
        if let Err(failure) = verify_that!(error, self) {
            panic!("\n{failure}");
        }
    }

    /// Panics, at the caller, unless `result` is an error that matches:
    /// `assert_that!(result, err(self))`.
    #[track_caller]
    pub fn assert_err<T: Debug>(
        &self,
        result: &BunsenResult<T>,
    ) {
        if let Err(failure) = verify_that!(result, err(self)) {
            panic!("\n{failure}");
        }
    }
}

impl MatcherBase for ErrorMatcher {}

impl<'a> Matcher<&'a BunsenError> for ErrorMatcher {
    fn matches(
        &self,
        actual: &'a BunsenError,
    ) -> MatcherResult {
        self.clauses
            .iter()
            .all(|c| c.matches(actual).is_match())
            .into()
    }

    fn describe(
        &self,
        matcher_result: MatcherResult,
    ) -> Description {
        let head = match matcher_result {
            MatcherResult::Match => "is a BunsenError which",
            MatcherResult::NoMatch => "is a BunsenError which misses one of",
        };
        if self.clauses.is_empty() {
            return "is any BunsenError".into();
        }
        Description::new().text(head).nested(
            self.clauses
                .iter()
                .map(|c| c.describe(MatcherResult::Match))
                .collect::<Description>()
                .bullet_list(),
        )
    }

    fn explain_match(
        &self,
        actual: &'a BunsenError,
    ) -> Description {
        let misses: Vec<Description> = self
            .clauses
            .iter()
            .filter(|c| c.matches(actual).is_no_match())
            .map(|c| c.explain_match(actual))
            .collect();
        if misses.is_empty() {
            return "which matches every clause".into();
        }
        Description::new()
            .text("which misses")
            .nested(misses.into_iter().collect::<Description>().bullet_list())
    }
}

impl fmt::Display for ErrorMatcher {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(f, "{}", self.describe(MatcherResult::Match))
    }
}

impl Debug for ErrorMatcher {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(f, "ErrorMatcher({self})")
    }
}

/// What an [`ErrorMatcher`] expected, every clause that missed, and the
/// error's report. `Display` prints all three.
#[derive(Clone, Debug)]
pub struct ErrorMismatch {
    /// The matcher's description.
    pub expected: String,
    /// One entry per clause that missed.
    pub misses: Vec<String>,
    /// The error's full report.
    pub actual: String,
}

impl fmt::Display for ErrorMismatch {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        writeln!(f, "ErrorMatcher failed")?;
        writeln!(f, "  expected: {}", self.expected)?;
        for (i, miss) in self.misses.iter().enumerate() {
            let label = if i == 0 {
                "  mismatch: "
            } else {
                "            "
            };
            writeln!(f, "{label}{miss}")?;
        }
        writeln!(f, "  actual:")?;
        for line in self.actual.lines() {
            writeln!(f, "    {line}")?;
        }
        Ok(())
    }
}

impl Error for ErrorMismatch {}

struct KindClause(Box<dyn Matcher<BunsenErrorKind>>);

impl MatcherBase for KindClause {}

impl<'a> Matcher<&'a BunsenError> for KindClause {
    fn matches(
        &self,
        actual: &'a BunsenError,
    ) -> MatcherResult {
        self.0.matches(actual.kind())
    }

    fn describe(
        &self,
        matcher_result: MatcherResult,
    ) -> Description {
        format!("has kind which {}", self.0.describe(matcher_result)).into()
    }

    fn explain_match(
        &self,
        actual: &'a BunsenError,
    ) -> Description {
        format!("kind was {}", actual.kind()).into()
    }
}

#[derive(Clone, Copy)]
enum Part {
    Message,
    Display,
    Details,
}

impl Part {
    fn name(self) -> &'static str {
        match self {
            Part::Message => "message",
            Part::Display => "display",
            Part::Details => "details",
        }
    }
}

struct TextClause {
    part: Part,
    matcher: BoxMatcher<str>,
}

impl TextClause {
    fn text(
        &self,
        error: &BunsenError,
    ) -> Option<String> {
        match self.part {
            Part::Message => Some(error.message().to_string()),
            Part::Display => Some(error.to_string()),
            Part::Details => error.details().map(ToString::to_string),
        }
    }
}

impl MatcherBase for TextClause {}

impl<'a> Matcher<&'a BunsenError> for TextClause {
    fn matches(
        &self,
        actual: &'a BunsenError,
    ) -> MatcherResult {
        self.text(actual)
            .is_some_and(|t| self.matcher.matches(t.as_str()).is_match())
            .into()
    }

    fn describe(
        &self,
        matcher_result: MatcherResult,
    ) -> Description {
        format!(
            "has {} which {}",
            self.part.name(),
            self.matcher.describe(matcher_result)
        )
        .into()
    }

    fn explain_match(
        &self,
        actual: &'a BunsenError,
    ) -> Description {
        match self.text(actual) {
            None => format!("had no {}", self.part.name()).into(),
            Some(text) => format!(
                "{} was {text:?}, {}",
                self.part.name(),
                self.matcher.explain_match(text.as_str())
            )
            .into(),
        }
    }
}

struct FrameClause {
    details: bool,
    matcher: BoxMatcher<str>,
}

impl FrameClause {
    fn texts<'a>(
        &self,
        error: &'a BunsenError,
    ) -> Vec<&'a str> {
        error
            .frames()
            .iter()
            .filter_map(|f| {
                if self.details {
                    f.details()
                } else {
                    Some(f.message())
                }
            })
            .collect()
    }
}

impl MatcherBase for FrameClause {}

impl<'a> Matcher<&'a BunsenError> for FrameClause {
    fn matches(
        &self,
        actual: &'a BunsenError,
    ) -> MatcherResult {
        self.texts(actual)
            .iter()
            .any(|t| self.matcher.matches(t).is_match())
            .into()
    }

    fn describe(
        &self,
        matcher_result: MatcherResult,
    ) -> Description {
        let what = if self.details {
            "a frame's details"
        } else {
            "a frame"
        };
        let none = match matcher_result {
            MatcherResult::Match => "",
            MatcherResult::NoMatch => " (none does)",
        };
        format!(
            "has {what} which {}{none}",
            self.matcher.describe(MatcherResult::Match)
        )
        .into()
    }

    fn explain_match(
        &self,
        actual: &'a BunsenError,
    ) -> Description {
        let what = if self.details {
            "frame details"
        } else {
            "frames"
        };
        format!("{what} were {:?}", self.texts(actual)).into()
    }
}

struct CauseClause<T: ?Sized> {
    matcher: Option<BoxMatcher<T>>,
    _t: PhantomData<fn(&T)>,
}

impl<T: ?Sized> MatcherBase for CauseClause<T> {}

impl<'a, T: Error + 'static> Matcher<&'a BunsenError> for CauseClause<T> {
    fn matches(
        &self,
        actual: &'a BunsenError,
    ) -> MatcherResult {
        match (actual.find::<T>(), &self.matcher) {
            (None, _) => MatcherResult::NoMatch,
            (Some(_), None) => MatcherResult::Match,
            (Some(cause), Some(m)) => m.matches(cause),
        }
    }

    fn describe(
        &self,
        _matcher_result: MatcherResult,
    ) -> Description {
        match &self.matcher {
            None => format!("has a cause {}", type_name::<T>()).into(),
            Some(m) => format!(
                "has a cause {} which {}",
                type_name::<T>(),
                m.describe(MatcherResult::Match)
            )
            .into(),
        }
    }

    fn explain_match(
        &self,
        actual: &'a BunsenError,
    ) -> Description {
        match (actual.find::<T>(), &self.matcher) {
            (None, _) => format!("no cause of type {} in the chain", type_name::<T>()).into(),
            (Some(cause), Some(m)) => {
                format!("cause {}: {}", type_name::<T>(), m.explain_match(cause)).into()
            }
            (Some(_), None) => "has the cause".into(),
        }
    }
}

struct MemberClause {
    index: Option<usize>,
    matcher: ErrorMatcher,
}

impl MatcherBase for MemberClause {}

impl<'a> Matcher<&'a BunsenError> for MemberClause {
    fn matches(
        &self,
        actual: &'a BunsenError,
    ) -> MatcherResult {
        let Some(multiple) = actual.find::<Multiple>() else {
            return MatcherResult::NoMatch;
        };
        match self.index {
            Some(i) => multiple
                .members
                .get(i)
                .is_some_and(|(_, e)| self.matcher.matches(e).is_match())
                .into(),
            None => multiple
                .members
                .iter()
                .any(|(_, e)| self.matcher.matches(e).is_match())
                .into(),
        }
    }

    fn describe(
        &self,
        _matcher_result: MatcherResult,
    ) -> Description {
        let head = match self.index {
            Some(i) => format!("has member {i} which"),
            None => String::from("has a member which"),
        };
        Description::new()
            .text(head)
            .nested(self.matcher.describe(MatcherResult::Match))
    }

    fn explain_match(
        &self,
        actual: &'a BunsenError,
    ) -> Description {
        match actual.find::<Multiple>() {
            None => "no Multiple in the chain".into(),
            Some(multiple) => match self.index {
                Some(i) => match multiple.members.get(i) {
                    None => format!("no member {i}; there are {}", multiple.members.len()).into(),
                    Some((label, e)) => Description::new()
                        .text(format!("member {i} ({label})"))
                        .nested(self.matcher.explain_match(e)),
                },
                None => format!("none of {} members matched", multiple.members.len()).into(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use googletest::prelude::{
        assert_that,
        err,
        matches_pattern,
    };

    use super::*;
    use crate::errors::{
        LookupError,
        LookupProblem,
        ResultContext,
        testing::predicate,
    };

    fn lookup() -> BunsenResult<()> {
        Err(BunsenError::lookup(LookupError::missing(
            "shard set",
            "large",
        )))
        .context_details(|| ("loading the corpus", "sets: tiny, small"))
    }

    /// Every kind of clause matches the error it describes: kind, message,
    /// display, frame, frame details, cause type, and cause predicate.
    #[test]
    fn test_all_clauses_match() {
        ErrorMatcher::kind(BunsenErrorKind::Lookup)
            .message_eq("no shard set \"large\"")
            .display_contains("loading the corpus: no shard set")
            .frame_contains("corpus")
            .frame_details_contains("tiny")
            .has_cause::<LookupError>()
            .cause(predicate("missing", |c: &LookupError| {
                c.problem == LookupProblem::Missing
            }))
            .assert_err(&lookup());
    }

    /// A cause clause takes any googletest matcher on the cause, such as
    /// `matches_pattern!`; the matcher goes under `err(..)` for a result.
    #[test]
    fn test_googletest_native() {
        assert_that!(
            lookup(),
            err(ErrorMatcher::lookup().cause(matches_pattern!(LookupError {
                problem: googletest::matchers::eq(&LookupProblem::Missing),
                ..
            })))
        );
    }

    /// A failed check lists every clause that missed, in order, and its text
    /// includes the error's report.
    #[test]
    fn test_every_miss_is_listed() {
        let e = lookup().unwrap_err();
        let miss = ErrorMatcher::kind(BunsenErrorKind::Policy)
            .message_contains("downloads")
            .details_contains("x")
            .check(&e)
            .unwrap_err();
        assert_eq!(miss.misses.len(), 3);
        assert_eq!(miss.misses[0], "kind was Lookup");
        assert!(
            miss.misses[1].starts_with("message was \"no shard set \\\"large\\\"\""),
            "{}",
            miss.misses[1]
        );
        assert_eq!(miss.misses[2], "had no details");
        let text = miss.to_string();
        assert!(text.contains("error[Lookup]: no shard set"), "{text}");
    }

    /// `member` and `any_member` match the members of a `Multiple`; a member
    /// index past the end misses.
    #[test]
    fn test_members() {
        let e: BunsenError = Multiple::new(
            "2 of 2 failed",
            vec![
                ("a".into(), BunsenError::unavailable("timed out")),
                ("b".into(), BunsenError::invalid_resource("bad digest")),
            ],
        )
        .into();
        ErrorMatcher::kind(BunsenErrorKind::InvalidResource)
            .member(0, ErrorMatcher::kind(BunsenErrorKind::Unavailable))
            .any_member(ErrorMatcher::new().message_contains("digest"))
            .assert(&e);
        assert!(
            ErrorMatcher::new()
                .member(5, ErrorMatcher::new())
                .matches(&e)
                .is_no_match()
        );
    }

    /// `assert_err` on an `Ok` panics, naming the value.
    #[test]
    #[should_panic(expected = "Actual: Ok(3)")]
    fn test_assert_err_on_ok() {
        let r: BunsenResult<i32> = Ok(3);
        ErrorMatcher::new().assert_err(&r);
    }

    /// Each kind's shorthand is `kind` of that kind.
    #[test]
    fn test_kind_shorthands() {
        for (shorthand, kind) in [
            (ErrorMatcher::illegal(), BunsenErrorKind::Illegal),
            (ErrorMatcher::internal(), BunsenErrorKind::Internal),
            (ErrorMatcher::policy(), BunsenErrorKind::Policy),
            (ErrorMatcher::lookup(), BunsenErrorKind::Lookup),
            (ErrorMatcher::unavailable(), BunsenErrorKind::Unavailable),
            (
                ErrorMatcher::invalid_resource(),
                BunsenErrorKind::InvalidResource,
            ),
            (ErrorMatcher::unsupported(), BunsenErrorKind::Unsupported),
        ] {
            assert_eq!(
                format!("{shorthand}"),
                format!("{}", ErrorMatcher::kind(kind)),
                "{kind:?}"
            );
        }
    }

    /// `constraint` matches a refusal by its `ConstraintError`'s owner and
    /// field, not by its words; another field, or another owner, misses.
    #[test]
    fn test_constraint() {
        let error: BunsenError = ConstraintError::zero_or_empty("ConvStemConfig", "convs").into();
        let refusal: BunsenResult<()> = Err(error.clone());
        ErrorMatcher::illegal()
            .constraint("ConvStemConfig", "convs")
            .assert_err(&refusal);
        assert!(
            ErrorMatcher::illegal()
                .constraint("ConvStemConfig", "pool")
                .matches(&error)
                .is_no_match()
        );
        assert!(
            ErrorMatcher::illegal()
                .constraint("ConvNetConfig", "convs")
                .matches(&error)
                .is_no_match()
        );
    }
}
