//! `assert_summarized`: googletest's report, with a summary of the actual.

use core::fmt::Debug;

use googletest::matcher::{
    Matcher,
    MatcherResult,
};

/// Asserts that `actual` matches `matcher`, as `assert_that!` does, but a
/// failure prints `summary` where `assert_that!` prints the actual's `Debug`.
///
/// This is for values whose `Debug` says nothing (burn's `Tensor` prints its
/// handle, not its values) or too much (a clip's every sample). The matchers
/// of such values ([`TensorMatcher`](super::TensorMatcher), the speech kits'
/// `AudioMatcher` and `TranscriptMatcher`) assert through it, and their
/// explanation of a miss carries what the summary leaves out.
///
/// ```
/// use bunsen::support::testing::matching::assert_summarized;
/// use googletest::prelude::*;
///
/// let samples = [0.0f32; 4096];
/// assert_summarized("the clip", &samples[..], "4096 samples", &len(eq(4096)));
/// ```
///
/// # Panics
/// When `matcher` does not match. The message names `value_of`, says what
/// `matcher` expects, then `summary` and `matcher`'s explanation of the miss.
#[track_caller]
pub fn assert_summarized<T: Debug + Copy>(
    value_of: &str,
    actual: T,
    summary: &str,
    matcher: &impl Matcher<T>,
) {
    if matcher.matches(actual).is_no_match() {
        panic!(
            "\nValue of: {value_of}\nExpected: {}\nActual: {summary},\n{}",
            matcher.describe(MatcherResult::Match),
            matcher.explain_match(actual).indent(),
        );
    }
}

#[cfg(test)]
mod tests {
    use googletest::matchers::{
        eq,
        len,
    };

    use super::*;

    /// A miss names the value, says what was expected, and prints the summary
    /// with the explanation, not the value's `Debug`.
    #[test]
    #[should_panic(
        expected = "Value of: the clip\nExpected: has length, which is equal to 3\n\
                               Actual: 2 samples,\n"
    )]
    fn test_a_miss_prints_the_summary() {
        assert_summarized("the clip", &[1.0f32, 2.0][..], "2 samples", &len(eq(3)));
    }

    /// A match does not panic.
    #[test]
    fn test_a_match_passes() {
        assert_summarized("the clip", &[1.0f32, 2.0][..], "2 samples", &len(eq(2)));
    }
}
