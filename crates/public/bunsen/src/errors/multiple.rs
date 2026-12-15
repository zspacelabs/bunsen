//! `Multiple`: several failures reported as one.

use alloc::{
    borrow::Cow,
    string::String,
    vec::Vec,
};
use core::fmt::{
    self,
    Write,
};

use crate::errors::{
    BunsenBlame,
    BunsenCause,
    BunsenError,
    BunsenErrorCategory,
    report::Pair,
};

/// Several failures reported as one: the parts of a batch that did not land,
/// the mirrors that all failed, the violations of a contract.
///
/// Each member is a labelled [`BunsenError`], kept whole, so a specialist can
/// read each member's category, blame and cause. Its
/// [details](BunsenCause::details) are one line per member.
///
/// As a [`BunsenCause`], its category and blame are one member's pair, never
/// mixed (see [`pair`](Self::pair)). A blame change on the error it becomes changes
/// the aggregate's own blame; its members keep theirs.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Multiple {
    /// One line: `"2 of 5 resources did not land"`.
    pub summary: String,
    /// The members, each with a label: a key, a URL, a subject.
    pub members: Vec<(String, BunsenError)>,
}

impl Multiple {
    /// `members` summed up as `summary`.
    pub fn new(
        summary: impl Into<String>,
        members: Vec<(String, BunsenError)>,
    ) -> Self {
        Self {
            summary: summary.into(),
            members,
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

    fn details(&self) -> Option<Cow<'_, str>> {
        if self.members.is_empty() {
            return None;
        }
        let mut text = String::new();
        for (i, (label, error)) in self.members.iter().enumerate() {
            if i > 0 {
                text.push('\n');
            }
            let _ = write!(
                text,
                "{label}: [{}] {error}",
                Pair(error.category(), error.blame())
            );
        }
        Some(Cow::Owned(text))
    }
}

#[cfg(test)]
mod tests {
    use alloc::{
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
            "2 of 2 failed",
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

    /// The details list each member as `<key>: [<category>/<blame>]
    /// <message>`, one per line.
    #[test]
    fn test_details() {
        let e: BunsenError = Multiple::new(
            "2 of 2 mirrors failed",
            vec![
                ("https://a".to_string(), BunsenError::transient("timed out")),
                ("https://b".to_string(), BunsenError::transient("503")),
            ],
        )
        .into();
        assert_eq!(e.category(), BunsenErrorCategory::Transient);
        assert_eq!(e.blame(), BunsenBlame::Environment);
        assert_eq!(
            e.details(),
            Some(
                "https://a: [Transient/Environment] timed out\n\
                 https://b: [Transient/Environment] 503"
            )
        );
        assert_eq!(e.find::<Multiple>().unwrap().members.len(), 2);
    }

    /// With no members, a `Multiple` is `Other` with no blame and no
    /// details.
    #[test]
    fn test_empty() {
        let e = BunsenError::from(Multiple::new("nothing failed", vec![]));
        assert_eq!(e.category(), BunsenErrorCategory::Other);
        assert_eq!(e.blame(), BunsenBlame::Unknown);
        assert_eq!(e.details(), None);
        assert!(e.find::<Multiple>().unwrap().members.is_empty());
    }
}
