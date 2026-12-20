//! `TokenizersError`: an error of the `tokenizers` crate, as a cause.

use core::{
    error::Error,
    fmt,
};

/// An error of the `tokenizers` crate, kept as the cause of a
/// [`BunsenError`](crate::errors::BunsenError).
///
/// The crate's errors are `Box<dyn Error + Send + Sync>`, which is not an
/// `Error` itself, so it cannot be a cause as it is; this wraps it. Its
/// `Display` is the crate's message, and its source is the boxed error's own
/// source, so the report prints the chain once.
/// [`find`](crate::errors::BunsenError::find) reaches it, and
/// [`get_ref`](Self::get_ref) gives the boxed error, to downcast.
///
/// It has no category of its own, so it is not a
/// [`BunsenCause`](crate::errors::BunsenCause): the same crate fails on a
/// file that does not parse (`Malformed`) and on a pattern bunsen wrote
/// (`Invariant`). The site states the category, with
/// [`or_category`](crate::errors::ForeignResultExt::or_category):
///
/// ```
/// use bunsen::{
///     errors::{
///         BunsenErrorCategory,
///         BunsenResult,
///         ForeignResultExt,
///     },
///     kits::support::tokens::TokenizersError,
/// };
///
/// fn parse(tokenizer_json: &str) -> BunsenResult<tokenizers::Tokenizer> {
///     tokenizer_json
///         .parse()
///         .map_err(TokenizersError::from)
///         .or_category(BunsenErrorCategory::Malformed, "a tokenizer.json")
/// }
///
/// let e = parse("{").unwrap_err();
/// assert_eq!(e.category(), BunsenErrorCategory::Malformed);
/// assert_eq!(e.to_string(), "a tokenizer.json");
/// assert!(e.find::<TokenizersError>().is_some());
/// ```
#[derive(Debug)]
pub struct TokenizersError(tokenizers::Error);

impl TokenizersError {
    /// The `tokenizers` crate's error, to downcast to its concrete type.
    pub fn get_ref(&self) -> &(dyn Error + Send + Sync + 'static) {
        &*self.0
    }
}

impl From<tokenizers::Error> for TokenizersError {
    fn from(error: tokenizers::Error) -> Self {
        Self(error)
    }
}

impl fmt::Display for TokenizersError {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

impl Error for TokenizersError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.0.source()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::{
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
    };

    /// A `tokenizers` error is the cause, findable, with its text in the
    /// report once and its boxed error reachable for a downcast.
    #[test]
    fn test_a_tokenizers_error_is_a_cause() {
        let parse = |json: &str| -> BunsenResult<tokenizers::Tokenizer> {
            json.parse()
                .map_err(TokenizersError::from)
                .or_category(BunsenErrorCategory::Malformed, "a tokenizer.json")
        };
        let e = parse("{").unwrap_err();
        assert_eq!(e.category(), BunsenErrorCategory::Malformed);
        assert_eq!(e.to_string(), "a tokenizer.json");
        let cause = e.find::<TokenizersError>().unwrap();
        assert!(
            cause
                .get_ref()
                .downcast_ref::<serde_json::Error>()
                .is_some()
        );
        let report = format!("{e:#}");
        let text = cause.to_string();
        assert_eq!(
            report.matches(&format!("caused by: {text}")).count(),
            1,
            "{report}"
        );
    }
}
