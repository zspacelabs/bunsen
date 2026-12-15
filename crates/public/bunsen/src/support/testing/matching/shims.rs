//! `text`, `value` and `predicate`: googletest matchers under bunsen's names.

use alloc::{
    format,
    string::String,
    vec::Vec,
};
use core::fmt::Debug;

use googletest::{
    matchers,
    matchers::{
        EqMatcher,
        PredicateMatcher,
    },
};

/// Matches what `f` accepts; `description` says what that is, as a noun
/// phrase ("a missing \"large\"").
///
/// A googletest `predicate(f).with_description(..)`: it describes itself as
/// "is {description}" and its miss as "is not {description}". The closure is
/// where a test binds the fields it cares about.
///
/// ```
/// use bunsen::errors::{
///     LookupError,
///     LookupProblem,
///     testing::predicate,
/// };
/// use googletest::prelude::*;
///
/// let m = predicate("a missing \"large\"", |c: &LookupError| {
///     c.problem == LookupProblem::Missing && c.key == "large"
/// });
/// assert_that!(LookupError::missing("shard set", "large"), m);
/// ```
pub fn predicate<T: ?Sized, F>(
    description: impl Into<String>,
    f: F,
) -> PredicateMatcher<F, String, String>
where
    F: Fn(&T) -> bool,
{
    let description = description.into();
    matchers::predicate(f)
        .with_description(format!("is {description}"), format!("is not {description}"))
}

/// Text matchers: googletest's, on `&str`.
pub mod text {
    use alloc::string::String;

    use googletest::{
        matchers,
        matchers::{
            EqMatcher,
            StrMatcher,
        },
    };

    /// Matches text equal to `text`.
    pub fn eq(text: impl Into<String>) -> EqMatcher<String> {
        matchers::eq(text.into())
    }

    /// Matches text that contains `text`.
    pub fn contains(text: impl Into<String>) -> StrMatcher<String> {
        matchers::contains_substring(text.into())
    }

    /// Matches text that starts with `text`.
    pub fn starts_with(text: impl Into<String>) -> StrMatcher<String> {
        matchers::starts_with(text.into())
    }

    /// Matches text that ends with `text`.
    pub fn ends_with(text: impl Into<String>) -> StrMatcher<String> {
        matchers::ends_with(text.into())
    }
}

/// Value matchers: googletest's, on a `Copy` value.
pub mod value {
    use super::*;

    /// Matches a value equal to `expected`.
    pub fn eq<T: Debug>(expected: T) -> EqMatcher<T> {
        matchers::eq(expected)
    }

    /// Matches a value equal to one of `expected`. The value is matched by
    /// copy, as googletest matches a `Copy` actual.
    pub fn one_of<T>(
        expected: impl IntoIterator<Item = T>
    ) -> PredicateMatcher<impl Fn(T) -> bool, String, String>
    where
        T: Debug + PartialEq + Copy,
    {
        let expected: Vec<T> = expected.into_iter().collect();
        let description = format!("{expected:?}");
        matchers::predicate(move |actual: T| expected.contains(&actual)).with_description(
            format!("is one of {description}"),
            format!("is not one of {description}"),
        )
    }
}
