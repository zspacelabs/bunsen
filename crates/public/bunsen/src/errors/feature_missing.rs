//! `FeatureMissing`: a request needs a cargo feature this build lacks.

use core::fmt;

use crate::errors::{
    BunsenBlame,
    BunsenCause,
    BunsenErrorCategory,
};

/// A valid request needs a cargo feature this build was compiled without.
///
/// As a [`BunsenCause`], its category is
/// [`Unsupported`](BunsenErrorCategory::Unsupported), blamed on the
/// [`Caller`](BunsenBlame::Caller): the code that built bunsen chose its
/// features, and building again with [`feature`](Self::feature) is the
/// remedy. Like any `Unsupported`, it is not a bug. A frame says what needed
/// the feature.
///
/// ```
/// use bunsen::errors::{
///     BunsenBlame,
///     BunsenError,
///     BunsenErrorCategory,
///     FeatureMissing,
/// };
///
/// let e = BunsenError::from(FeatureMissing::new("fetch"))
///     .context("fetching hf:org/repo");
/// assert_eq!(e.category(), BunsenErrorCategory::Unsupported);
/// assert_eq!(e.blame(), BunsenBlame::Caller);
/// assert!(!e.is_bug());
/// assert_eq!(
///     e.to_string(),
///     "fetching hf:org/repo: this build lacks the cargo feature `fetch`"
/// );
/// assert_eq!(e.find::<FeatureMissing>().unwrap().feature, "fetch");
/// ```
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FeatureMissing {
    /// The cargo feature, as the `Cargo.toml` of the crate that has it names
    /// it: `"fetch"`, `"tokenizer"`.
    pub feature: &'static str,
}

impl FeatureMissing {
    /// The request needs the cargo feature `feature`.
    pub fn new(feature: &'static str) -> Self {
        Self { feature }
    }
}

impl fmt::Display for FeatureMissing {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(f, "this build lacks the cargo feature `{}`", self.feature)
    }
}

impl core::error::Error for FeatureMissing {}

impl BunsenCause for FeatureMissing {
    fn category(&self) -> BunsenErrorCategory {
        BunsenErrorCategory::Unsupported
    }

    fn blame(&self) -> BunsenBlame {
        BunsenBlame::Caller
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::BunsenError;

    /// A `FeatureMissing` converts to an `Unsupported` blamed on the caller,
    /// not a bug, with no details, that still carries it.
    #[test]
    fn test_cause() {
        let e = BunsenError::from(FeatureMissing::new("tokenizer"));
        assert_eq!(e.category(), BunsenErrorCategory::Unsupported);
        assert_eq!(e.blame(), BunsenBlame::Caller);
        assert!(!e.is_bug());
        assert_eq!(e.details(), None);
        assert_eq!(
            e.find::<FeatureMissing>(),
            Some(&FeatureMissing::new("tokenizer"))
        );
    }
}
