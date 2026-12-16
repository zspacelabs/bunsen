//! `TensorKeySetError`: a checkpoint's tensors are not a module's parameters.

use alloc::{
    borrow::Cow,
    format,
    string::String,
    vec::Vec,
};
use core::fmt;

use crate::errors::{
    BunsenCause,
    BunsenErrorCategory,
};

/// A checkpoint's tensors, by name, are not the set of a module's
/// parameters: parameters no tensor loads, or tensors the module has no
/// parameter for.
///
/// Raised by the loads that hold a checkpoint to a module:
/// [`apply_named_tensors`](super::apply_named_tensors) and
/// [`Rekey::check_load`](crate::burner::module::Rekey::check_load) for the
/// parameters no tensor loads, and the kits' loaders that refuse a tensor the
/// model has no parameter for.
///
/// As a [`BunsenCause`], its category is
/// [`Malformed`](BunsenErrorCategory::Malformed), blamed on the
/// [`Resource`](crate::errors::BunsenBlame::Resource): the checkpoint does
/// not match the model it declares. Its one-line `Display` names the first
/// few of each list; every name is in its [details](BunsenCause::details),
/// one per line.
///
/// ```
/// use bunsen::{
///     data::formats::TensorKeySetError,
///     errors::{
///         BunsenError,
///         BunsenErrorCategory,
///     },
/// };
///
/// let e = BunsenError::from(TensorKeySetError::missing(["head.weight"]));
/// assert_eq!(e.category(), BunsenErrorCategory::Malformed);
/// assert_eq!(
///     e.to_string(),
///     "the tensors lack 1 of the model's parameters: head.weight"
/// );
/// assert_eq!(e.details(), Some("missing: head.weight"));
/// assert_eq!(
///     e.find::<TensorKeySetError>().unwrap().missing,
///     ["head.weight"]
/// );
/// ```
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TensorKeySetError {
    /// The module's parameter paths no tensor loads.
    pub missing: Vec<String>,

    /// The tensor names the module has no parameter for.
    pub unexpected: Vec<String>,
}

impl TensorKeySetError {
    /// How many names of each list the one-line `Display` shows; the
    /// details hold them all.
    pub const MAX_SHOWN: usize = 8;

    /// The module's parameters at `paths` are loaded by no tensor.
    pub fn missing<I, S>(paths: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            missing: paths.into_iter().map(Into::into).collect(),
            unexpected: Vec::new(),
        }
    }

    /// The module has no parameter for the tensors `names`.
    pub fn unexpected<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            missing: Vec::new(),
            unexpected: names.into_iter().map(Into::into).collect(),
        }
    }
}

/// The first [`TensorKeySetError::MAX_SHOWN`] of `names`, then `...` when
/// there are more.
fn write_shown(
    f: &mut fmt::Formatter<'_>,
    names: &[String],
) -> fmt::Result {
    let shown = names.len().min(TensorKeySetError::MAX_SHOWN);
    f.write_str(&names[..shown].join(", "))?;
    if shown < names.len() {
        f.write_str(", ...")?;
    }
    Ok(())
}

impl fmt::Display for TensorKeySetError {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        if !self.missing.is_empty() {
            write!(
                f,
                "the tensors lack {} of the model's parameters: ",
                self.missing.len()
            )?;
            write_shown(f, &self.missing)?;
        }
        if !self.unexpected.is_empty() {
            if !self.missing.is_empty() {
                f.write_str("; ")?;
            }
            write!(
                f,
                "the model has no parameter for {} of the tensors: ",
                self.unexpected.len()
            )?;
            write_shown(f, &self.unexpected)?;
        }
        Ok(())
    }
}

impl core::error::Error for TensorKeySetError {}

impl BunsenCause for TensorKeySetError {
    fn category(&self) -> BunsenErrorCategory {
        BunsenErrorCategory::Malformed
    }

    fn details(&self) -> Option<Cow<'_, str>> {
        let lines: Vec<String> = self
            .missing
            .iter()
            .map(|path| format!("missing: {path}"))
            .chain(
                self.unexpected
                    .iter()
                    .map(|name| format!("unexpected: {name}")),
            )
            .collect();
        (!lines.is_empty()).then(|| Cow::Owned(lines.join("\n")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::{
        BunsenBlame,
        BunsenError,
        testing::ErrorMatcher,
    };

    /// Both lists in one line, the first few of each, and every name in the
    /// details; a `Malformed` blamed on the resource.
    #[test]
    fn test_display_and_details() {
        let names: Vec<String> = (0..10).map(|i| format!("t{i}")).collect();
        let cause = TensorKeySetError {
            missing: vec!["a".into()],
            unexpected: names,
        };
        assert_eq!(
            cause.to_string(),
            "the tensors lack 1 of the model's parameters: a; the model has no parameter for 10 \
             of the tensors: t0, t1, t2, t3, t4, t5, t6, t7, ..."
        );
        let e = BunsenError::from(cause);
        assert_eq!(e.blame(), BunsenBlame::Resource);
        ErrorMatcher::malformed()
            .details_contains("missing: a\nunexpected: t0\n")
            .details_contains("unexpected: t9")
            .assert(&e);
        assert_eq!(
            TensorKeySetError::unexpected(["x"]).to_string(),
            "the model has no parameter for 1 of the tensors: x"
        );
    }
}
