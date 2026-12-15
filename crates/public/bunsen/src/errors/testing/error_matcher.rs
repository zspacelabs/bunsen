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
    BunsenBlame,
    BunsenError,
    BunsenErrorCategory,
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

/// A matcher on a [`BunsenError`], built fluently from clauses: the category,
/// the blame, the message, the one-line `Display`, a frame, the details, the
/// full report, a typed cause, the members of a [`Multiple`].
///
/// It is a googletest [`Matcher`] on `&BunsenError`, so it goes straight into
/// `assert_that!` and `expect_that!`, and under `err(..)` for a result. Every
/// clause must match; a failure explains each clause that missed.
///
/// ```
/// use bunsen::errors::{
///     BunsenBlame,
///     BunsenError,
///     BunsenErrorCategory,
///     ResultContext,
///     testing::ErrorMatcher,
/// };
/// use googletest::prelude::*;
///
/// let e =
///     BunsenError::refused("downloads are off").context("fetching \"large\"");
///
/// assert_that!(
///     e,
///     ErrorMatcher::category(BunsenErrorCategory::Refused)
///         .blame(BunsenBlame::User)
///         .message_eq("downloads are off")
///         .display_contains("fetching \"large\": ")
/// );
///
/// let r: Result<(), BunsenError> = Err(e.clone());
/// assert_that!(r, err(ErrorMatcher::refused()));
///
/// let miss = ErrorMatcher::category(BunsenErrorCategory::Absent)
///     .check(&e)
///     .unwrap_err();
/// assert!(miss.to_string().contains("category was Refused"));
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

    /// A matcher for errors of `category`, at any blame:
    /// `new().with_category(category)`.
    pub fn category(category: BunsenErrorCategory) -> Self {
        Self::new().with_category(category)
    }

    /// A matcher for [`Constraint`](BunsenErrorCategory::Constraint) errors, at any
    /// blame, as [`BunsenError::constraint`] makes them.
    pub fn constraint() -> Self {
        Self::category(BunsenErrorCategory::Constraint)
    }

    /// A matcher for [`Invariant`](BunsenErrorCategory::Invariant) errors, at any
    /// blame, as [`BunsenError::invariant`] makes them.
    pub fn invariant() -> Self {
        Self::category(BunsenErrorCategory::Invariant)
    }

    /// A matcher for [`Refused`](BunsenErrorCategory::Refused) errors, at any
    /// blame, as [`BunsenError::refused`] makes them.
    pub fn refused() -> Self {
        Self::category(BunsenErrorCategory::Refused)
    }

    /// A matcher for [`Mismatch`](BunsenErrorCategory::Mismatch) errors, at any
    /// blame, as [`BunsenError::mismatch`] makes them.
    pub fn mismatch() -> Self {
        Self::category(BunsenErrorCategory::Mismatch)
    }

    /// A matcher for [`Absent`](BunsenErrorCategory::Absent) errors, at any
    /// blame, as [`BunsenError::absent`] makes them.
    pub fn absent() -> Self {
        Self::category(BunsenErrorCategory::Absent)
    }

    /// A matcher for [`Transient`](BunsenErrorCategory::Transient) errors, at any
    /// blame, as [`BunsenError::transient`] makes them.
    pub fn transient() -> Self {
        Self::category(BunsenErrorCategory::Transient)
    }

    /// A matcher for [`Malformed`](BunsenErrorCategory::Malformed) errors, at any
    /// blame, as [`BunsenError::malformed`] makes them.
    pub fn malformed() -> Self {
        Self::category(BunsenErrorCategory::Malformed)
    }

    /// A matcher for [`Unsupported`](BunsenErrorCategory::Unsupported) errors, at any
    /// blame, as [`BunsenError::unsupported`] makes them.
    pub fn unsupported() -> Self {
        Self::category(BunsenErrorCategory::Unsupported)
    }

    /// A matcher for [`Sys`](BunsenErrorCategory::Sys) errors, at any
    /// blame, as [`BunsenError::sys`] makes them.
    pub fn sys() -> Self {
        Self::category(BunsenErrorCategory::Sys)
    }

    /// A matcher for [`Other`](BunsenErrorCategory::Other) errors, at any
    /// blame, as [`BunsenError::other`] makes them.
    pub fn other() -> Self {
        Self::category(BunsenErrorCategory::Other)
    }

    fn clause(
        mut self,
        clause: impl for<'a> Matcher<&'a BunsenError> + 'static,
    ) -> Self {
        self.clauses.push(Box::new(clause));
        self
    }

    /// The category is `category`.
    pub fn with_category(
        self,
        category: BunsenErrorCategory,
    ) -> Self {
        self.with_category_matching(value::eq(category))
    }

    /// The category matches `matcher`, such as
    /// [`value::one_of`](crate::errors::testing::value::one_of).
    pub fn with_category_matching(
        self,
        matcher: impl Matcher<BunsenErrorCategory> + 'static,
    ) -> Self {
        self.clause(CategoryClause(Box::new(matcher)))
    }

    /// The blame is `blame`.
    ///
    /// The shorthands match any blame; a test states the blame where it is
    /// what the test is about: a boundary's pass-through, a site that sets it.
    pub fn blame(
        self,
        blame: BunsenBlame,
    ) -> Self {
        self.clause(BlameClause(blame))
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

    /// The full [report](BunsenError::report) (`{:#}`) matches `matcher`: for
    /// what only the report prints, such as a [`Multiple`]'s tree.
    pub fn report(
        self,
        matcher: impl for<'a> Matcher<&'a str> + 'static,
    ) -> Self {
        self.clause(TextClause {
            part: Part::Report,
            matcher: Box::new(matcher),
        })
    }

    /// The full report (`{:#}`) contains `text`.
    pub fn report_contains(
        self,
        text: &str,
    ) -> Self {
        self.report(text::contains(text))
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
    pub fn constraint_on(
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

struct CategoryClause(Box<dyn Matcher<BunsenErrorCategory>>);

impl MatcherBase for CategoryClause {}

impl<'a> Matcher<&'a BunsenError> for CategoryClause {
    fn matches(
        &self,
        actual: &'a BunsenError,
    ) -> MatcherResult {
        self.0.matches(actual.category())
    }

    fn describe(
        &self,
        matcher_result: MatcherResult,
    ) -> Description {
        format!("has category which {}", self.0.describe(matcher_result)).into()
    }

    fn explain_match(
        &self,
        actual: &'a BunsenError,
    ) -> Description {
        format!("category was {}", actual.category()).into()
    }
}

struct BlameClause(BunsenBlame);

impl MatcherBase for BlameClause {}

impl<'a> Matcher<&'a BunsenError> for BlameClause {
    fn matches(
        &self,
        actual: &'a BunsenError,
    ) -> MatcherResult {
        (actual.blame() == self.0).into()
    }

    fn describe(
        &self,
        matcher_result: MatcherResult,
    ) -> Description {
        match matcher_result {
            MatcherResult::Match => format!("has blame {}", self.0).into(),
            MatcherResult::NoMatch => format!("has a blame other than {}", self.0).into(),
        }
    }

    fn explain_match(
        &self,
        actual: &'a BunsenError,
    ) -> Description {
        format!("blame was {}", actual.blame()).into()
    }
}

#[derive(Clone, Copy)]
enum Part {
    Message,
    Display,
    Details,
    Report,
}

impl Part {
    fn name(self) -> &'static str {
        match self {
            Part::Message => "message",
            Part::Display => "display",
            Part::Details => "details",
            Part::Report => "report",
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
            Part::Report => Some(format!("{error:#}")),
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
        Err(BunsenError::absent(LookupError::missing(
            "shard set",
            "large",
        )))
        .context_details(|| ("loading the corpus", "sets: tiny, small"))
    }

    /// Every kind of clause matches the error it describes: category, blame,
    /// message, display, frame, frame details, cause type, and cause
    /// predicate.
    #[test]
    fn test_all_clauses_match() {
        ErrorMatcher::category(BunsenErrorCategory::Absent)
            .blame(BunsenBlame::User)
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
            err(ErrorMatcher::absent().cause(matches_pattern!(LookupError {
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
        let miss = ErrorMatcher::category(BunsenErrorCategory::Refused)
            .blame(BunsenBlame::Caller)
            .message_contains("downloads")
            .details_contains("x")
            .check(&e)
            .unwrap_err();
        assert_eq!(miss.misses.len(), 4);
        assert_eq!(miss.misses[0], "category was Absent");
        assert_eq!(miss.misses[1], "blame was User");
        assert!(
            miss.misses[2].starts_with("message was \"no shard set \\\"large\\\"\""),
            "{}",
            miss.misses[2]
        );
        assert_eq!(miss.misses[3], "had no details");
        let text = miss.to_string();
        assert!(text.contains("error[Absent/User]: no shard set"), "{text}");
    }

    /// `member` and `any_member` match the members of a `Multiple`, and
    /// `report_contains` its tree; a member index past the end misses.
    #[test]
    fn test_members() {
        let e: BunsenError = Multiple::new(
            "could not fetch",
            vec![
                ("a".into(), BunsenError::transient("timed out")),
                ("b".into(), BunsenError::malformed("bad digest")),
            ],
        )
        .into();
        ErrorMatcher::category(BunsenErrorCategory::Malformed)
            .member(0, ErrorMatcher::category(BunsenErrorCategory::Transient))
            .any_member(ErrorMatcher::new().message_contains("digest"))
            .report_contains("  | b:\n  |   error[Malformed/Resource]: bad digest")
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

    /// Each category's shorthand is `category` of that category.
    #[test]
    fn test_category_shorthands() {
        use BunsenErrorCategory as C;
        for (shorthand, category) in [
            (ErrorMatcher::constraint(), C::Constraint),
            (ErrorMatcher::invariant(), C::Invariant),
            (ErrorMatcher::refused(), C::Refused),
            (ErrorMatcher::mismatch(), C::Mismatch),
            (ErrorMatcher::absent(), C::Absent),
            (ErrorMatcher::transient(), C::Transient),
            (ErrorMatcher::malformed(), C::Malformed),
            (ErrorMatcher::unsupported(), C::Unsupported),
            (ErrorMatcher::sys(), C::Sys),
            (ErrorMatcher::other(), C::Other),
        ] {
            assert_eq!(
                format!("{shorthand}"),
                format!("{}", ErrorMatcher::category(category)),
                "{category:?}"
            );
        }
    }

    /// `blame` matches the blame alone: a shorthand matches at any blame.
    #[test]
    fn test_blame() {
        let e = BunsenError::constraint("x").blame_passed(BunsenBlame::User);
        ErrorMatcher::constraint().assert(&e);
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .assert(&e);
        assert!(
            ErrorMatcher::constraint()
                .blame(BunsenBlame::Caller)
                .matches(&e)
                .is_no_match()
        );
    }

    /// `constraint_on` matches a refusal by its `ConstraintError`'s owner and
    /// field, not by its words; another field, or another owner, misses.
    #[test]
    fn test_constraint_on() {
        let error: BunsenError = ConstraintError::zero_or_empty("ConvStemConfig", "convs").into();
        let refusal: BunsenResult<()> = Err(error.clone());
        ErrorMatcher::constraint()
            .constraint_on("ConvStemConfig", "convs")
            .assert_err(&refusal);
        assert!(
            ErrorMatcher::constraint()
                .constraint_on("ConvStemConfig", "pool")
                .matches(&error)
                .is_no_match()
        );
        assert!(
            ErrorMatcher::constraint()
                .constraint_on("ConvNetConfig", "convs")
                .matches(&error)
                .is_no_match()
        );
    }
}
