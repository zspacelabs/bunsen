//! `BunsenErrorCategory`: what happened.

use core::fmt;

use crate::errors::BunsenBlame;

/// What happened, in a [`BunsenError`](crate::errors::BunsenError): the
/// error's category.
///
/// A category says what went wrong, not who must change for the operation to
/// succeed; that is the error's [blame](BunsenBlame). Each category has a
/// [default blame](Self::default_blame), which an error built without one
/// carries. The [module docs](crate::errors#categories-and-blame) say which
/// category fits which failure, and what derives from the pair.
///
/// The set is closed: a subsystem with failures of its own names them with a
/// cause type, and binds each to a category.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BunsenErrorCategory {
    /// A stated rule broke: a value is zero, out of range, not a multiple, or
    /// disagrees with another.
    ///
    /// The rule is written down, in the `# Errors` or `# Panics` section of
    /// the function that checks it, or in a
    /// [`ConstraintError`](crate::errors::ConstraintError). Whose value broke
    /// it is the blame: [`Caller`](BunsenBlame::Caller) by default, or
    /// [`User`](BunsenBlame::User) where a person typed it. A computed value
    /// that breaks its own postcondition (a non-finite output) is a
    /// `Constraint` too, its blame [`Unknown`](BunsenBlame::Unknown) unless
    /// the site knows.
    Constraint,

    /// An internal assumption broke: code reached a state its own logic rules
    /// out.
    Invariant,

    /// A setting forbids the operation: downloads are off, the cache is
    /// offline, a model is over the memory budget.
    ///
    /// The operation is valid, and would succeed if the setting allowed it.
    Refused,

    /// A check against an expectation found a difference: values that differ
    /// from a baseline, a digest that is not the pinned one, an audit that
    /// does not match.
    Mismatch,

    /// A key did not resolve: a name someone asked for, a file or a URL is
    /// missing, forbidden, a duplicate, undeclared, or out of range. The
    /// [`LookupError`](crate::errors::LookupError) cause says which key, in
    /// which namespace, and why, and lists the keys there are.
    ///
    /// A key missing inside a document is not `Absent`: the document is
    /// [`Malformed`](Self::Malformed).
    Absent,

    /// Not reachable now: trying again later may succeed.
    Transient,

    /// Something read from outside the program is present, but is not what
    /// was expected: a file in the wrong format, a checkpoint that does not
    /// match its model, a key missing inside a document.
    Malformed,

    /// A valid request this code, or this build, does not do: an operation
    /// that is not implemented, a variant of an outside format bunsen does not
    /// build, a capability the loaded model lacks (blamed on the
    /// [`Resource`](BunsenBlame::Resource)), a feature that was not compiled
    /// in (blamed on the [`Caller`](BunsenBlame::Caller), with a
    /// [`FeatureMissing`](crate::errors::FeatureMissing) cause).
    Unsupported,

    /// The host failed: a full disk, a read-only file system, a thread that
    /// would not spawn, a device or backend error.
    Sys,

    /// Not classified: usually a foreign error passed through as it is.
    ///
    /// A bail-out for code downstream of bunsen, not a category of failure;
    /// bunsen itself raises it only for an empty
    /// [`Multiple`](crate::errors::Multiple). An `Other` that reaches a log is
    /// a prompt to give its site a real category.
    Other,
}

impl BunsenErrorCategory {
    /// The blame an error of this category carries when the site that raises
    /// it states none.
    ///
    /// | Category | Default blame |
    /// |----------|---------------|
    /// | `Constraint` | `Caller` |
    /// | `Invariant` | `Bunsen` |
    /// | `Refused` | `User` |
    /// | `Mismatch` | `Resource` |
    /// | `Absent` | `User` |
    /// | `Transient` | `Environment` |
    /// | `Malformed` | `Resource` |
    /// | `Unsupported` | `Bunsen` (not a bug) |
    /// | `Sys` | `Environment` |
    /// | `Other` | `Unknown` |
    pub fn default_blame(self) -> BunsenBlame {
        match self {
            Self::Constraint => BunsenBlame::Caller,
            Self::Invariant => BunsenBlame::Bunsen,
            Self::Refused => BunsenBlame::User,
            Self::Mismatch => BunsenBlame::Resource,
            Self::Absent => BunsenBlame::User,
            Self::Transient => BunsenBlame::Environment,
            Self::Malformed => BunsenBlame::Resource,
            Self::Unsupported => BunsenBlame::Bunsen,
            Self::Sys => BunsenBlame::Environment,
            Self::Other => BunsenBlame::Unknown,
        }
    }

    /// The category's name, as `Display` prints it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Constraint => "Constraint",
            Self::Invariant => "Invariant",
            Self::Refused => "Refused",
            Self::Mismatch => "Mismatch",
            Self::Absent => "Absent",
            Self::Transient => "Transient",
            Self::Malformed => "Malformed",
            Self::Unsupported => "Unsupported",
            Self::Sys => "Sys",
            Self::Other => "Other",
        }
    }
}

impl fmt::Display for BunsenErrorCategory {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each category's default blame is the decided one.
    #[test]
    fn test_default_blame() {
        use BunsenBlame::*;
        use BunsenErrorCategory::*;
        for (category, blame) in [
            (Constraint, Caller),
            (Invariant, Bunsen),
            (Refused, User),
            (Mismatch, Resource),
            (Absent, User),
            (Transient, Environment),
            (Malformed, Resource),
            (Unsupported, Bunsen),
            (Sys, Environment),
            (Other, Unknown),
        ] {
            assert_eq!(category.default_blame(), blame, "{category}");
        }
    }

    /// A category displays as its variant name.
    #[test]
    fn test_display() {
        assert_eq!(BunsenErrorCategory::Malformed.to_string(), "Malformed");
    }
}
