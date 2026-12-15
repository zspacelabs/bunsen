//! `Multiple`: several failures reported as one.

use alloc::{
    string::String,
    vec::Vec,
};
use core::fmt;

use crate::errors::{
    BunsenBlame,
    BunsenCause,
    BunsenError,
    BunsenErrorCategory,
    BunsenResult,
};

/// Several failures reported as one: the parts of a batch that did not land,
/// the mirrors that all failed, the violations of a contract.
///
/// Each member is a labelled [`BunsenError`], kept whole, so a specialist can
/// read each member's category, blame and cause. The
/// [report](BunsenError::report) of the error it becomes is a tree: each
/// member's own report, indented under its label, and a member that is itself
/// a `Multiple` nests its own members one level further in. The one-line
/// `Display` is the summary.
///
/// [`collect`](Self::collect) (or a [`Violations`](crate::errors::Violations))
/// is how a batch reports its failures: it applies the one collapse rule, so a
/// single failure is reported as itself.
///
/// As a [`BunsenCause`], its category and blame are one member's pair, never
/// mixed (see [`pair`](Self::pair)). A blame change on the error it becomes changes
/// the aggregate's own blame; its members keep theirs.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Multiple {
    /// One line, the caller's: what the batch could not do, such as
    /// `"could not fetch the shards"`. The members are not counted in it: the
    /// report lists them.
    pub summary: String,
    /// The members, each with a label: a key, a URL, a subject. An empty
    /// label is for a member whose own message names its subject.
    pub members: Vec<(String, BunsenError)>,
}

impl Multiple {
    /// `members` summed up as `summary`.
    ///
    /// This builds the aggregate whatever the number of members;
    /// [`collect`](Self::collect) is the form a batch reports with.
    pub fn new(
        summary: impl Into<String>,
        members: Vec<(String, BunsenError)>,
    ) -> Self {
        Self {
            summary: summary.into(),
            members,
        }
    }

    /// The failures of a batch, reported as one by the one collapse rule:
    ///
    /// - no member: `Ok(())`;
    /// - one member: that error itself, under a frame of its label (when the
    ///   label is not empty), under a frame of `summary`, both at the caller's
    ///   location. Its category, blame and cause are its own;
    /// - more: an error with a `Multiple` of them as its cause, whose message
    ///   is `summary` and whose pair is [`pair`](Self::pair)'s.
    ///
    /// `summary` is the caller's: it says what the batch could not do, so it
    /// reads as the message of the aggregate and as the frame over a single
    /// failure alike (`"could not fetch the shards"`). No count is added; the
    /// report lists the members.
    ///
    /// ```
    /// use bunsen::errors::{
    ///     BunsenError,
    ///     BunsenErrorCategory,
    ///     Multiple,
    /// };
    ///
    /// assert!(Multiple::collect("could not fetch the shards", vec![]).is_ok());
    ///
    /// let one = Multiple::collect(
    ///     "could not fetch the shards",
    ///     vec![("shard_1".to_string(), BunsenError::transient("timed out"))],
    /// )
    /// .unwrap_err();
    /// assert_eq!(
    ///     one.to_string(),
    ///     "could not fetch the shards: shard_1: timed out"
    /// );
    /// assert!(one.find::<Multiple>().is_none());
    ///
    /// let two = Multiple::collect(
    ///     "could not fetch the shards",
    ///     vec![
    ///         ("shard_1".to_string(), BunsenError::transient("timed out")),
    ///         ("shard_2".to_string(), BunsenError::malformed("bad header")),
    ///     ],
    /// )
    /// .unwrap_err();
    /// assert_eq!(two.to_string(), "could not fetch the shards");
    /// assert_eq!(two.category(), BunsenErrorCategory::Malformed);
    /// assert_eq!(two.find::<Multiple>().unwrap().members.len(), 2);
    /// assert!(
    ///     format!("{two:#}").contains(
    ///         "  | shard_2:\n  |   error[Malformed/Resource]: bad header"
    ///     )
    /// );
    /// ```
    #[track_caller]
    pub fn collect(
        summary: impl Into<String>,
        mut members: Vec<(String, BunsenError)>,
    ) -> BunsenResult<()> {
        match members.len() {
            0 => Ok(()),
            1 => {
                let (label, error) = members.pop().expect("one member");
                let error = if label.is_empty() {
                    error
                } else {
                    error.context(label)
                };
                Err(error.context(summary.into()))
            }
            _ => Err(BunsenError::from(Self::new(summary, members))),
        }
    }

    /// The category and blame of the aggregate: one member's pair, never
    /// mixed.
    ///
    /// The members' shared pair when they all agree (all
    /// [`Transient`](BunsenErrorCategory::Transient) /
    /// [`Environment`](BunsenBlame::Environment) gives that, so a generic
    /// consumer retries only when a retry can help them all). Otherwise the
    /// most extreme member's: the first [bug](BunsenError::is_bug) blamed on
    /// [`Bunsen`](BunsenBlame::Bunsen), then the first blamed on the
    /// [`Caller`](BunsenBlame::Caller), then the first member that is not
    /// `Transient`. [`Other`](BunsenErrorCategory::Other) with an
    /// [`Unknown`](BunsenBlame::Unknown) blame with no members.
    pub fn pair(&self) -> (BunsenErrorCategory, BunsenBlame) {
        let errors = || self.members.iter().map(|(_, e)| e);
        let pair = |e: &BunsenError| (e.category(), e.blame());
        let Some(first) = errors().next() else {
            return (BunsenErrorCategory::Other, BunsenBlame::Unknown);
        };
        if errors().all(|e| pair(e) == pair(first)) {
            return pair(first);
        }
        errors()
            .find(|e| e.is_bug() && e.blame() == BunsenBlame::Bunsen)
            .or_else(|| errors().find(|e| e.is_bug() && e.blame() == BunsenBlame::Caller))
            .or_else(|| errors().find(|e| e.category() != BunsenErrorCategory::Transient))
            .map_or(pair(first), pair)
    }
}

impl fmt::Display for Multiple {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        f.write_str(&self.summary)
    }
}

impl core::error::Error for Multiple {}

impl BunsenCause for Multiple {
    fn category(&self) -> BunsenErrorCategory {
        self.pair().0
    }

    fn blame(&self) -> BunsenBlame {
        self.pair().1
    }
}

#[cfg(test)]
mod tests {
    use alloc::{
        format,
        string::ToString,
        vec,
    };

    use super::*;
    use crate::errors::LookupError;

    /// A `Multiple` takes the members' pair when they all agree; otherwise a
    /// `Bunsen` bug wins, then a `Caller` bug, then the first member that is
    /// not `Transient`; with no members it is `Other` with no blame.
    #[test]
    fn test_pair() {
        use BunsenBlame as B;
        use BunsenErrorCategory as C;
        let m = |es: Vec<BunsenError>| {
            Multiple::new("x", es.into_iter().map(|e| ("k".to_string(), e)).collect()).pair()
        };
        assert_eq!(
            m(vec![
                BunsenError::transient("a"),
                BunsenError::transient("b")
            ]),
            (C::Transient, B::Environment)
        );
        assert_eq!(
            m(vec![
                BunsenError::transient("a"),
                BunsenError::malformed("b")
            ]),
            (C::Malformed, B::Resource)
        );
        assert_eq!(
            m(vec![
                BunsenError::refused("a"),
                BunsenError::constraint("b"),
                BunsenError::invariant("c"),
            ]),
            (C::Invariant, B::Bunsen)
        );
        assert_eq!(
            m(vec![
                BunsenError::refused("a"),
                BunsenError::constraint("b")
            ]),
            (C::Constraint, B::Caller)
        );
        // An `Unsupported` blamed on bunsen is not a bug: it does not win.
        assert_eq!(
            m(vec![
                BunsenError::unsupported("a"),
                BunsenError::absent(LookupError::missing("column", "x")),
            ]),
            (C::Unsupported, B::Bunsen)
        );
        assert_eq!(m(vec![]), (C::Other, B::Unknown));
    }

    /// A blame change on the aggregate changes its own blame; its members
    /// keep theirs.
    #[test]
    fn test_blame_change_is_the_wrappers() {
        let e: BunsenError = Multiple::new(
            "could not check",
            vec![
                ("a".to_string(), BunsenError::constraint("x")),
                ("b".to_string(), BunsenError::constraint("y")),
            ],
        )
        .into();
        let e = e.blame_passed(BunsenBlame::User);
        assert_eq!(e.blame(), BunsenBlame::User);
        let multiple = e.find::<Multiple>().unwrap();
        assert!(
            multiple
                .members
                .iter()
                .all(|(_, m)| m.blame() == BunsenBlame::Caller)
        );
    }

    /// `collect` applies the one collapse rule: none is `Ok`; one is that
    /// error, under frames of its label and the summary, with its own pair
    /// and no `Multiple`; more is a `Multiple` whose message is the summary
    /// as given, with no count, and whose pair follows `pair`.
    #[test]
    fn test_collect() {
        assert!(Multiple::collect("could not fetch", vec![]).is_ok());

        let e = Multiple::collect(
            "could not fetch",
            vec![(
                "https://a".to_string(),
                BunsenError::absent(LookupError::missing("file", "x")),
            )],
        )
        .unwrap_err();
        assert_eq!(e.category(), BunsenErrorCategory::Absent);
        assert_eq!(e.blame(), BunsenBlame::User);
        assert!(e.find::<Multiple>().is_none());
        assert!(e.find::<LookupError>().is_some());
        assert_eq!(e.to_string(), "could not fetch: https://a: no file \"x\"");
        assert_eq!(e.frames()[0].message(), "https://a");
        assert_eq!(e.frames()[1].message(), "could not fetch");
        assert!(e.frames()[1].location().file().ends_with("multiple.rs"));

        let e = Multiple::collect(
            "could not fetch",
            vec![(String::new(), BunsenError::transient("timed out"))],
        )
        .unwrap_err();
        assert_eq!(e.to_string(), "could not fetch: timed out");

        let e = Multiple::collect(
            "could not fetch",
            vec![
                ("https://a".to_string(), BunsenError::transient("timed out")),
                ("https://b".to_string(), BunsenError::transient("503")),
            ],
        )
        .unwrap_err();
        assert_eq!(e.message(), "could not fetch");
        assert_eq!(e.to_string(), "could not fetch");
        assert_eq!(e.category(), BunsenErrorCategory::Transient);
        assert_eq!(e.blame(), BunsenBlame::Environment);
        assert_eq!(e.details(), None);
        assert!(e.location().file().ends_with("multiple.rs"));
        let multiple = e.find::<Multiple>().unwrap();
        assert_eq!(multiple.summary, "could not fetch");
        assert_eq!(multiple.members.len(), 2);

        // The pair rule decides a mixed batch: a `Caller` bug wins over the
        // rest.
        let e = Multiple::collect(
            "could not check",
            vec![
                ("a".to_string(), BunsenError::refused("off")),
                ("b".to_string(), BunsenError::constraint("zero")),
                ("c".to_string(), BunsenError::transient("timed out")),
            ],
        )
        .unwrap_err();
        assert_eq!(
            (e.category(), e.blame()),
            (BunsenErrorCategory::Constraint, BunsenBlame::Caller)
        );
    }

    /// With no members, a `Multiple` is `Other` with no blame and no
    /// details; its report prints no tree.
    #[test]
    fn test_empty() {
        let e = BunsenError::from(Multiple::new("nothing failed", vec![]));
        assert_eq!(e.category(), BunsenErrorCategory::Other);
        assert_eq!(e.blame(), BunsenBlame::Unknown);
        assert_eq!(e.details(), None);
        assert!(e.find::<Multiple>().unwrap().members.is_empty());
        assert_eq!(format!("{e:#}").lines().count(), 2);
    }
}
