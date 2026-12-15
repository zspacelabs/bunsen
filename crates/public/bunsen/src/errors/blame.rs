//! `BunsenBlame`: who must change.

use core::fmt;

/// Who must change for an operation to succeed, in a
/// [`BunsenError`](crate::errors::BunsenError): the error's blame.
///
/// The [category](crate::errors::BunsenErrorCategory) says what happened; the
/// blame says whose fault it is. An error starts with its category's
/// [default blame](crate::errors::BunsenErrorCategory::default_blame), and a
/// layer that knows where a value came from changes it, with
/// [`with_blame`](crate::errors::BunsenError::with_blame) or
/// [`blame_passed`](crate::errors::BunsenError::blame_passed). The
/// [module docs](crate::errors#categories-and-blame) say how.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BunsenBlame {
    /// The calling code: it passed a value, or made a call, that it should
    /// not have. A bug in the caller.
    Caller,

    /// Bunsen's own code. A bug in bunsen, unless the category is
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported): a
    /// capability bunsen lacks.
    Bunsen,

    /// A person: the value came from a flag, a path, a config they wrote, or
    /// text they typed.
    User,

    /// Content that was fetched or read is wrong: a file, a download, a cache
    /// entry, a checkpoint.
    Resource,

    /// The environment: the network, the host, a remote server.
    Environment,

    /// Not known here: a boundary that knows where the value came from should
    /// set it.
    Unknown,
}

impl BunsenBlame {
    /// The blame's name, as `Display` prints it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Caller => "Caller",
            Self::Bunsen => "Bunsen",
            Self::User => "User",
            Self::Resource => "Resource",
            Self::Environment => "Environment",
            Self::Unknown => "Unknown",
        }
    }
}

impl fmt::Display for BunsenBlame {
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

    /// A blame displays as its variant name.
    #[test]
    fn test_display() {
        assert_eq!(BunsenBlame::Environment.to_string(), "Environment");
    }
}
