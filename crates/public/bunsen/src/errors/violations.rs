//! `Violations`: a batch's failures, recorded by subject and reported as one.

use alloc::{
    string::String,
    vec::Vec,
};

use crate::errors::{
    BunsenError,
    BunsenResult,
    Multiple,
};

/// Collects every failure of a batch or a check, rather than stopping at the
/// first, and reports them as one with [`Multiple::collect`].
///
/// Each failure is a [`BunsenError`] recorded against a subject: a key, a
/// file, an entry name. The subject is the member's label, as given; an empty
/// subject is for an error whose own message names it.
/// [`into_result`](Self::into_result) applies the one collapse rule: `Ok(())`
/// with nothing recorded, the error itself (under its subject and the summary,
/// as frames) with one, and a [`Multiple`] of them under the summary with more.
///
/// ```
/// use bunsen::errors::{
///     BunsenError,
///     BunsenErrorCategory,
///     Violations,
/// };
///
/// let mut violations = Violations::new("the config is not valid");
/// let width = violations.record("width", Ok::<_, BunsenError>(640));
/// assert_eq!(width, Some(640));
/// violations.push("depth", BunsenError::constraint("must be positive"));
/// violations.push("heads", BunsenError::constraint("must divide the width"));
///
/// let e = violations.into_result().unwrap_err();
/// assert_eq!(e.to_string(), "the config is not valid");
/// assert_eq!(e.category(), BunsenErrorCategory::Constraint);
/// let report = format!("{e:#}");
/// assert!(report.contains(
///     "  | depth:\n  |   error[Constraint/Caller]: must be positive"
/// ));
/// ```
#[must_use = "violations are reported only by `into_result`"]
#[derive(Clone, Debug)]
pub struct Violations {
    summary: String,
    members: Vec<(String, BunsenError)>,
}

impl Violations {
    /// None yet, to be reported under `summary`: the caller's line saying
    /// what the batch could not do. No count is added to it.
    pub fn new(summary: impl Into<String>) -> Self {
        Self {
            summary: summary.into(),
            members: Vec::new(),
        }
    }

    /// Records `error` against `subject`.
    pub fn push(
        &mut self,
        subject: impl Into<String>,
        error: BunsenError,
    ) {
        self.members.push((subject.into(), error));
    }

    /// Records `result`'s error, if any, against `subject`.
    ///
    /// # Returns
    /// The `Ok` value, or `None` when the error was recorded.
    pub fn record<T>(
        &mut self,
        subject: impl Into<String>,
        result: BunsenResult<T>,
    ) -> Option<T> {
        match result {
            Ok(value) => Some(value),
            Err(error) => {
                self.push(subject, error);
                None
            }
        }
    }

    /// Whether nothing is recorded.
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// How many failures are recorded.
    pub fn len(&self) -> usize {
        self.members.len()
    }

    /// The failures, reported as one by [`Multiple::collect`] under the
    /// summary.
    ///
    /// # Errors
    /// The one recorded error, under frames of its subject (when not empty)
    /// and the summary; with more, an error with a [`Multiple`] cause whose
    /// message is the summary and whose category and blame are
    /// [`Multiple::pair`]'s.
    #[track_caller]
    pub fn into_result(self) -> BunsenResult<()> {
        Multiple::collect(self.summary, self.members)
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use super::*;
    use crate::errors::{
        BunsenBlame,
        BunsenErrorCategory,
        LookupError,
    };

    /// Nothing recorded is `Ok`, whatever `record` saw succeed.
    #[test]
    fn test_none_is_ok() {
        assert!(Violations::new("x").into_result().is_ok());

        let mut violations = Violations::new("x");
        assert_eq!(violations.record("a", Ok::<_, BunsenError>(3)), Some(3));
        assert!(violations.is_empty());
        assert!(violations.into_result().is_ok());
    }

    /// One failure is the error itself, under frames of its subject and the
    /// summary, with its own pair and cause, and no `Multiple`; an empty
    /// subject adds no frame.
    #[test]
    fn test_one_is_itself() {
        let mut violations = Violations::new("the table is not valid");
        let missing: BunsenResult<()> =
            Err(BunsenError::absent(LookupError::missing("column", "x")));
        assert_eq!(violations.record("columns", missing), None);
        assert_eq!(violations.len(), 1);
        let e = violations.into_result().unwrap_err();
        assert_eq!(e.category(), BunsenErrorCategory::Absent);
        assert_eq!(e.blame(), BunsenBlame::User);
        assert_eq!(e.find::<LookupError>().unwrap().key, "x");
        assert!(e.find::<Multiple>().is_none());
        assert_eq!(
            e.to_string(),
            "the table is not valid: columns: no column \"x\""
        );
        assert_eq!(e.frames().len(), 2);
        assert!(e.frames()[0].location().file().ends_with("violations.rs"));

        let mut violations = Violations::new("the table is not valid");
        violations.push("", BunsenError::malformed("no header"));
        let e = violations.into_result().unwrap_err();
        assert_eq!(e.to_string(), "the table is not valid: no header");
        assert_eq!(e.frames().len(), 1);
    }

    /// More failures are a `Multiple` under the summary, with no count, its
    /// members labelled by subject in order, its pair by `Multiple::pair`.
    #[test]
    fn test_many_is_a_multiple() {
        let mut violations = Violations::new("the table is not valid");
        violations.push("a", BunsenError::transient("timed out"));
        violations.push("b", BunsenError::invariant("lost a row"));
        violations.push("c".to_string(), BunsenError::malformed("no header"));
        let e = violations.into_result().unwrap_err();
        assert_eq!(e.to_string(), "the table is not valid");
        assert_eq!(e.message(), "the table is not valid");
        assert_eq!(
            (e.category(), e.blame()),
            (BunsenErrorCategory::Invariant, BunsenBlame::Bunsen)
        );
        let multiple = e.find::<Multiple>().unwrap();
        assert_eq!(multiple.summary, "the table is not valid");
        let labels: Vec<&str> = multiple.members.iter().map(|(l, _)| l.as_str()).collect();
        assert_eq!(labels, ["a", "b", "c"]);
        assert!(e.location().file().ends_with("violations.rs"));
    }
}
