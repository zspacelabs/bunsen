//! `FeatureMissing`: a request needs a cargo feature this build lacks.

use core::{
    fmt,
    panic::Location,
};

use crate::errors::{
    BunsenBlame,
    BunsenError,
    BunsenErrorCategory,
};

/// A valid request needs a cargo feature this build was compiled without.
///
/// Its category, through `From`, is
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

impl From<FeatureMissing> for BunsenError {
    #[track_caller]
    fn from(error: FeatureMissing) -> Self {
        BunsenError::from_cause_blamed(
            BunsenErrorCategory::Unsupported,
            BunsenBlame::Caller,
            error,
            Location::caller(),
        )
    }
}
