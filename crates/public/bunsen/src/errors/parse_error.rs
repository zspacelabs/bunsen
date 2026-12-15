//! `ParseError`: text or bytes did not parse.

use alloc::{
    borrow::Cow,
    string::{
        String,
        ToString,
    },
    sync::Arc,
};
use core::{
    error::Error,
    fmt,
};

/// Text or bytes did not parse as what was asked for.
///
/// A `ParseError` has no category of its own: whether the text was outside
/// data ([`Malformed`](crate::errors::BunsenErrorCategory::Malformed)), or a
/// value that breaks a rule of its syntax
/// ([`Constraint`](crate::errors::BunsenErrorCategory::Constraint), blamed on
/// the [`User`](crate::errors::BunsenBlame::User) for text a person typed,
/// on the [`Caller`](crate::errors::BunsenBlame::Caller) for text the program
/// supplied) is for the site to say, with
/// [`BunsenError::from_cause`](crate::errors::BunsenError::from_cause) and
/// [`with_blame`](crate::errors::BunsenError::with_blame).
///
/// ```
/// use bunsen::errors::{
///     BunsenError,
///     BunsenErrorCategory,
///     ParseError,
/// };
///
/// let e = BunsenError::from_cause(
///     BunsenErrorCategory::Malformed,
///     ParseError::new("tiktoken vocab line")
///         .at("vocab.tiktoken:3")
///         .because("not two fields"),
/// );
/// assert_eq!(
///     e.to_string(),
///     "vocab.tiktoken:3: cannot parse tiktoken vocab line: not two fields"
/// );
/// ```
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ParseError {
    /// What the text should have been: `"dtype"`, `"safetensors header"`.
    pub what: Cow<'static, str>,
    /// Where the text came from, if known: a path, `path:line`, a row.
    pub at: Option<String>,
    /// The offending text, if short enough to show.
    pub input: Option<String>,
    /// Why it did not parse, in words.
    pub reason: Option<String>,
    /// The parser's own error, if any;
    /// [`BunsenError::find`](crate::errors::BunsenError::find) reaches it.
    pub source: Option<Arc<dyn Error + Send + Sync + 'static>>,
}

impl ParseError {
    /// The text did not parse as `what`.
    pub fn new(what: impl Into<Cow<'static, str>>) -> Self {
        Self {
            what: what.into(),
            at: None,
            input: None,
            reason: None,
            source: None,
        }
    }

    /// Sets where the text came from.
    pub fn at(
        mut self,
        at: impl fmt::Display,
    ) -> Self {
        self.at = Some(at.to_string());
        self
    }

    /// Sets the offending text.
    pub fn input(
        mut self,
        input: impl fmt::Display,
    ) -> Self {
        self.input = Some(input.to_string());
        self
    }

    /// Sets why it did not parse, in words.
    pub fn because(
        mut self,
        reason: impl fmt::Display,
    ) -> Self {
        self.reason = Some(reason.to_string());
        self
    }

    /// Sets the parser's own error.
    ///
    /// Without a [reason](Self::because), its text follows the parse error's
    /// own in `Display`. With one, the reason is the text, and the parser's
    /// error is the [`source`](Error::source), so a report prints it under
    /// the parse error as "caused by". Either way
    /// [`BunsenError::find`](crate::errors::BunsenError::find) reaches it.
    pub fn with_source<E>(
        mut self,
        source: E,
    ) -> Self
    where
        E: Error + Send + Sync + 'static,
    {
        self.source = Some(Arc::new(source));
        self
    }
}

impl fmt::Display for ParseError {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        if let Some(at) = &self.at {
            write!(f, "{at}: ")?;
        }
        write!(f, "cannot parse {}", self.what)?;
        if let Some(input) = &self.input {
            write!(f, " {input:?}")?;
        }
        if let Some(reason) = &self.reason {
            write!(f, ": {reason}")?;
        } else if let Some(source) = &self.source {
            write!(f, ": {source}")?;
        }
        Ok(())
    }
}

impl Error for ParseError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        let source = self.source.as_deref()?;
        if self.reason.is_some() {
            // The reason is the text, so the source's text comes next.
            Some(source)
        } else {
            // The source's text is already in this error's `Display`; its own
            // source, if any, comes next.
            source.source()
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::format;
    use core::num::ParseIntError;

    use super::*;
    use crate::errors::{
        BunsenBlame,
        BunsenError,
        BunsenErrorCategory,
        testing::ErrorMatcher,
    };

    /// A parse error prints `cannot parse <what> "<input>"`, and with a place
    /// and a source prints `<place>: cannot parse <what>: <source>`.
    #[test]
    fn test_display() {
        assert_eq!(
            ParseError::new("dtype").input("f99").to_string(),
            "cannot parse dtype \"f99\""
        );
        let int_err = "x".parse::<u32>().unwrap_err();
        let e = ParseError::new("grid shape")
            .at("--grid")
            .with_source(int_err);
        assert_eq!(
            e.to_string(),
            "--grid: cannot parse grid shape: invalid digit found in string"
        );
    }

    /// Without a reason, the parser's error is in `Display`, so `source()`
    /// skips it; `find` still reaches it, and a report prints its text once.
    #[test]
    fn test_a_source_in_the_text_is_findable() {
        let e = ParseError::new("grid shape")
            .at("--grid")
            .with_source("x".parse::<u32>().unwrap_err());
        assert!(e.source().is_none());

        let e = BunsenError::from_cause(BunsenErrorCategory::Constraint, e)
            .with_blame(BunsenBlame::User)
            .context("reading the flags");
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .message_eq("--grid: cannot parse grid shape: invalid digit found in string")
            .frame_contains("reading the flags")
            .has_cause::<ParseError>()
            .has_cause::<ParseIntError>()
            .assert(&e);
        let report = format!("{e:#}");
        assert_eq!(
            report.matches("invalid digit found in string").count(),
            1,
            "{report}"
        );
    }

    /// With a reason, the reason is the text and the parser's error is the
    /// `source()`: a report prints it as "caused by", and `find` reaches it.
    #[test]
    fn test_a_source_under_a_reason_is_kept() {
        let e = ParseError::new("tiktoken rank")
            .at("vocab.tiktoken:3")
            .because("not a rank")
            .with_source("x".parse::<u32>().unwrap_err());
        assert_eq!(
            e.to_string(),
            "vocab.tiktoken:3: cannot parse tiktoken rank: not a rank"
        );
        assert_eq!(
            e.source().map(ToString::to_string).as_deref(),
            Some("invalid digit found in string")
        );

        let e = BunsenError::from_cause(BunsenErrorCategory::Malformed, e);
        ErrorMatcher::malformed()
            .blame(BunsenBlame::Resource)
            .message_eq("vocab.tiktoken:3: cannot parse tiktoken rank: not a rank")
            .has_cause::<ParseError>()
            .has_cause::<ParseIntError>()
            .assert(&e);
        let report = format!("{e:#}");
        assert!(
            report.contains("caused by: invalid digit found in string"),
            "{report}"
        );

        let e = BunsenError::malformed("reading the vocab").with_cause(
            ParseError::new("tiktoken rank")
                .because("not a rank")
                .with_source("x".parse::<u32>().unwrap_err()),
        );
        ErrorMatcher::malformed()
            .has_cause::<ParseIntError>()
            .assert(&e);
        let report = format!("{e:#}");
        assert!(
            report.contains(
                "caused by: cannot parse tiktoken rank: not a rank\ncaused by: invalid digit found \
                 in string"
            ),
            "{report}"
        );
    }
}
