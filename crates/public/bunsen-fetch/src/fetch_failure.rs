//! `FetchFailure`: why a fetch failed on the network side.
use std::{
    borrow::Cow,
    fmt,
    sync::Arc,
    time::Duration,
};

use bunsen_errors::{
    BunsenCause,
    BunsenError,
    BunsenErrorCategory,
    DigestMismatch,
    DigestOrigin,
    LookupError,
    LookupProblem,
};

use crate::{
    hub_token,
    is_hub_url,
};

/// Why a fetch from a URL failed on the network side: the cause of the
/// errors the fetch functions return for the server, the transport, or the
/// bytes.
///
/// A generic consumer reads only the error's category and blame. A handler
/// with its own recovery, such as the mirror loop of bunsen's disk cache,
/// reads this cause with [`BunsenError::find`] to tell a mirror that is down
/// from one that does not have the file or served the wrong bytes.
///
/// As a [`BunsenCause`], the variant picks the category, at the category's
/// default blame:
///
/// - [`Status`](Self::Status) 401, 403, 404 and 410 are
///   [`Absent`](BunsenErrorCategory::Absent). A 401 or 403 from the Hugging
///   Face Hub carries [help](BunsenError::help): what a gated repo needs, a
///   token ([`hub_token`]) or its terms accepted.
/// - [`Status`](Self::Status) 408, 429 and 5xx, [`Transport`](Self::Transport)
///   and [`ShortTransfer`](Self::ShortTransfer) are
///   [`Transient`](BunsenErrorCategory::Transient): a retry may succeed.
/// - [`Digest`](Self::Digest) is a [`Mismatch`](BunsenErrorCategory::Mismatch),
///   and any other status [`Malformed`](BunsenErrorCategory::Malformed).
///
/// The fetch functions build their error with
/// [`into_error`](Self::into_error), which puts a lookup status (401, 403,
/// 404, 410) under a [`LookupError`] for the URL, as every `Absent` of a
/// missing key is; `BunsenError::from` keeps the failure as the cause
/// itself. Under either, `find::<FetchFailure>()` reaches it.
///
/// A failure of the local disk under a transfer (the `.partial`, its
/// directory, the rename) is not a fetch failure: it is sorted by its
/// `io::Error`, with the local path, through [`sys_at`](bunsen_errors::sys_at).
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum FetchFailure {
    /// The server answered with an error status.
    Status {
        /// The URL requested.
        url: String,
        /// The HTTP status.
        status: u16,
        /// How long the server asked the client to wait before retrying
        /// (`Retry-After`, in seconds), when it said.
        retry_after: Option<Duration>,
    },

    /// No usable response, or the body stream broke: a refused or dropped
    /// connection, a DNS or TLS failure, a timeout.
    Transport {
        /// The URL requested.
        url: String,
        /// The transport's error.
        source: Arc<ureq::Error>,
    },

    /// The body ended short of its `Content-Length`.
    ShortTransfer {
        /// The URL requested.
        url: String,
        /// Bytes received.
        received: u64,
        /// Bytes the server declared.
        expected: u64,
    },

    /// The bytes do not match the pinned digest; its origin is a
    /// [`DigestOrigin::Download`] naming the URL.
    Digest(DigestMismatch),
}

impl FetchFailure {
    /// The URL the failed fetch requested.
    pub fn url(&self) -> &str {
        match self {
            Self::Status { url, .. }
            | Self::Transport { url, .. }
            | Self::ShortTransfer { url, .. } => url,
            Self::Digest(mismatch) => match &mismatch.origin {
                DigestOrigin::Download { url } => url,
                DigestOrigin::AtRest | DigestOrigin::Bundled => &mismatch.subject,
            },
        }
    }

    /// The error the fetch functions return for this failure.
    ///
    /// A status that says the URL does not resolve (401 `Unauthorized`, 403
    /// `Denied`, 404 and 410 `Missing`) is an
    /// [`Absent`](BunsenErrorCategory::Absent) whose cause is a
    /// [`LookupError`] for the URL, with this failure under it, and whose
    /// message is the lookup's (`"<url>: not found"`); the help is this
    /// failure's. Anything else is `BunsenError::from(self)`. Either way
    /// [`find`](BunsenError::find) reaches this failure.
    #[track_caller]
    pub fn into_error(self) -> BunsenError {
        let Some(problem) = self.lookup_problem() else {
            return BunsenError::from(self);
        };
        let help = self.help().map(Cow::into_owned);
        let lookup = LookupError::url(self.url(), problem).with_source(self);
        let error = BunsenError::from(lookup);
        match help {
            Some(help) => error.with_help(help),
            None => error,
        }
    }

    /// The lookup problem a status means, if it is one.
    fn lookup_problem(&self) -> Option<LookupProblem> {
        match self {
            Self::Status { status: 401, .. } => Some(LookupProblem::Unauthorized),
            Self::Status { status: 403, .. } => Some(LookupProblem::Denied),
            Self::Status {
                status: 404 | 410, ..
            } => Some(LookupProblem::Missing),
            _ => None,
        }
    }
}

impl fmt::Display for FetchFailure {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        match self {
            Self::Status {
                url,
                status,
                retry_after,
            } => {
                write!(f, "{url}: HTTP status {status}")?;
                if let Some(after) = retry_after {
                    write!(f, " (retry after {}s)", after.as_secs())?;
                }
                Ok(())
            }
            Self::Transport { url, source } => write!(f, "{url}: {source}"),
            Self::ShortTransfer {
                url,
                received,
                expected,
            } => write!(f, "{url}: short transfer, {received} of {expected} bytes"),
            Self::Digest(mismatch) => write!(f, "{mismatch}"),
        }
    }
}

impl std::error::Error for FetchFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Transport { source, .. } => Some(source.as_ref()),
            Self::Digest(mismatch) => Some(mismatch),
            Self::Status { .. } | Self::ShortTransfer { .. } => None,
        }
    }
}

impl BunsenCause for FetchFailure {
    fn category(&self) -> BunsenErrorCategory {
        match self {
            Self::Status { status, .. } => match status {
                401 | 403 | 404 | 410 => BunsenErrorCategory::Absent,
                408 | 429 | 500..=599 => BunsenErrorCategory::Transient,
                _ => BunsenErrorCategory::Malformed,
            },
            Self::Transport { .. } | Self::ShortTransfer { .. } => BunsenErrorCategory::Transient,
            Self::Digest(_) => BunsenErrorCategory::Mismatch,
        }
    }

    /// For a 401 or 403 from the Hub: what a gated repo needs, by whether a
    /// token was sent.
    fn help(&self) -> Option<Cow<'_, str>> {
        let Self::Status {
            url,
            status: 401 | 403,
            ..
        } = self
        else {
            return None;
        };
        if !is_hub_url(url) {
            return None;
        }
        Some(Cow::Borrowed(if hub_token().is_some() {
            "the Hub refused the token: a gated repo needs its terms accepted on its page, by the \
             token's account"
        } else {
            "no Hub token (`HF_TOKEN`, or `hf auth login`): a gated repo needs one, its terms \
             accepted on its page"
        }))
    }
}

#[cfg(test)]
mod tests {
    use bunsen_errors::testing::{
        ErrorMatcher,
        predicate,
    };

    use super::*;

    fn status(
        url: &str,
        status: u16,
    ) -> FetchFailure {
        FetchFailure::Status {
            url: url.to_string(),
            status,
            retry_after: None,
        }
    }

    /// Each status picks its category; a lookup status keeps the failure
    /// under its `LookupError`, where `find` still reaches it.
    #[test]
    fn test_categories() {
        use BunsenErrorCategory::*;
        for (code, category) in [
            (401, Absent),
            (403, Absent),
            (404, Absent),
            (410, Absent),
            (408, Transient),
            (429, Transient),
            (500, Transient),
            (503, Transient),
            (400, Malformed),
            (418, Malformed),
        ] {
            let failure = status("https://h.example/f", code);
            assert_eq!(failure.category(), category, "{code}");
            assert_eq!(failure.into_error().category(), category, "{code}");
        }
        for (code, problem) in [
            (401, LookupProblem::Unauthorized),
            (403, LookupProblem::Denied),
            (410, LookupProblem::Missing),
        ] {
            ErrorMatcher::category(Absent)
                .cause(predicate("the problem", move |l: &LookupError| {
                    l.problem == problem
                }))
                .has_cause::<FetchFailure>()
                .assert(&status("https://h.example/f", code).into_error());
        }

        let short = FetchFailure::ShortTransfer {
            url: "u".to_string(),
            received: 3,
            expected: 10,
        }
        .into_error();
        assert_eq!(short.category(), Transient);
        assert_eq!(short.to_string(), "u: short transfer, 3 of 10 bytes");

        let digest = FetchFailure::Digest(DigestMismatch::new(
            "f",
            DigestOrigin::Download {
                url: "u".to_string(),
            },
            "aa",
            "bb",
        ))
        .into_error();
        assert_eq!(digest.category(), Mismatch);
        assert_eq!(digest.find::<FetchFailure>().unwrap().url(), "u");
        assert!(digest.find::<DigestMismatch>().is_some());
    }

    /// A lookup status's error reads as the lookup, `<url>: not found`; the
    /// blanket `From` keeps the same category, with the failure as the
    /// cause and its text as the message.
    #[test]
    fn test_lookup_status_message() {
        let url = "https://h.example/f";
        ErrorMatcher::absent()
            .message_eq(&format!("{url}: not found"))
            .report_contains(&format!("{url}: HTTP status 404"))
            .assert(&status(url, 404).into_error());
        ErrorMatcher::absent()
            .message_eq(&format!("{url}: HTTP status 404"))
            .has_cause::<FetchFailure>()
            .assert(&BunsenError::from(status(url, 404)));
    }

    /// The error is located where `into_error` is called, for a lookup
    /// status and for any other failure.
    #[test]
    fn test_location_is_the_caller() {
        let lookup_line = line!() + 1;
        let lookup = status("https://h.example/f", 404).into_error();
        let other_line = line!() + 1;
        let other = status("https://h.example/f", 503).into_error();
        for (error, line) in [(lookup, lookup_line), (other, other_line)] {
            assert_eq!(error.location().file(), file!());
            assert_eq!(error.location().line(), line);
        }
    }

    /// A Hub refusal advises what a gated repo needs, token or not, as help,
    /// not a frame; another host's says nothing of the Hub, nor does a Hub
    /// 404.
    #[test]
    fn test_hub_refusal_help() {
        let hub_url = "https://huggingface.co/datasets/o/r/resolve/main/f";
        for code in [401, 403] {
            let hub = status(hub_url, code).into_error();
            assert_eq!(hub.category(), BunsenErrorCategory::Absent);
            assert!(hub.frames().is_empty(), "{hub:#}");
            assert_eq!(hub.help().len(), 1, "{hub:#}");
            assert!(hub.help()[0].contains("a gated repo"), "{hub:#}");
            let other = status("https://h.example/f", code).into_error();
            assert!(!format!("{other:#}").contains("gated"), "{code}");
        }
        assert!(status(hub_url, 404).into_error().help().is_empty());
    }
}
