//! Fetch: a URL streamed into the cache, hashed as it lands.

use alloc::{
    fmt,
    sync::Arc,
};
use core::time::Duration;
use std::path::Path;

use super::{
    TransferObserver,
    files::io_at,
};
use crate::errors::{
    BunsenError,
    BunsenErrorCategory,
    BunsenResult,
    DigestMismatch,
    DigestOrigin,
    LookupError,
    LookupProblem,
};

/// Why a fetch from a URL failed: the cause of the errors [`fetch_file`]
/// returns for the network side of a transfer.
///
/// A generic consumer reads only the error's category and blame. A handler with
/// its own recovery, such as the mirror loop of
/// [`BunsenDiskCache::fetch_from_urls`](super::BunsenDiskCache::fetch_from_urls),
/// reads this cause with [`BunsenError::find`] to tell a mirror that is down
/// from one that served the wrong bytes.
///
/// The category comes from the variant, through its own `From` (it is not a
/// [`BunsenCause`](crate::errors::BunsenCause): a failure that is a lookup
/// becomes a [`LookupError`] cause, with this failure under it):
///
/// - [`Status`](Self::Status) 401, 403, 404 and 410 are an
///   [`Absent`](BunsenErrorCategory::Absent) whose [`LookupError`]
///   (`Unauthorized`, `Denied`, `Missing`) wraps this failure;
///   `find::<FetchFailure>()` still reaches it. A 401 or 403 from the Hugging
///   Face Hub carries [help](BunsenError::help): what a gated repo needs, a
///   token or its terms accepted.
/// - [`Status`](Self::Status) 408, 429 and 5xx, [`Transport`](Self::Transport)
///   and [`ShortTransfer`](Self::ShortTransfer) are
///   [`Transient`](BunsenErrorCategory::Transient): a retry may succeed.
/// - [`Digest`](Self::Digest) is a [`Mismatch`](BunsenErrorCategory::Mismatch),
///   and any other status [`Malformed`](BunsenErrorCategory::Malformed).
///
/// A failure of the local disk under a transfer (the `.partial`, its
/// directory, the rename) is not a fetch failure: it is sorted by its
/// `io::Error`, with the local path, through [`sys_at`](crate::errors::sys_at).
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

impl core::error::Error for FetchFailure {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Transport { source, .. } => Some(source.as_ref()),
            Self::Digest(mismatch) => Some(mismatch),
            Self::Status { .. } | Self::ShortTransfer { .. } => None,
        }
    }
}

impl From<FetchFailure> for BunsenError {
    #[track_caller]
    fn from(failure: FetchFailure) -> Self {
        let (category, lookup) = match &failure {
            FetchFailure::Status { status, .. } => match status {
                401 => (
                    BunsenErrorCategory::Absent,
                    Some(LookupProblem::Unauthorized),
                ),
                403 => (BunsenErrorCategory::Absent, Some(LookupProblem::Denied)),
                404 | 410 => (BunsenErrorCategory::Absent, Some(LookupProblem::Missing)),
                408 | 429 | 500..=599 => (BunsenErrorCategory::Transient, None),
                _ => (BunsenErrorCategory::Malformed, None),
            },
            FetchFailure::Transport { .. } | FetchFailure::ShortTransfer { .. } => {
                (BunsenErrorCategory::Transient, None)
            }
            FetchFailure::Digest(_) => (BunsenErrorCategory::Mismatch, None),
        };
        match lookup {
            Some(problem) => {
                let url = failure.url().to_string();
                let refused =
                    matches!(problem, LookupProblem::Unauthorized | LookupProblem::Denied)
                        && bunsen_fetch::is_hub_url(&url);
                let error =
                    BunsenError::absent(LookupError::url(url, problem).with_source(failure));
                if !refused {
                    error
                } else if bunsen_fetch::hub_token().is_some() {
                    error.with_help(
                        "the Hub refused the token: a gated repo needs its terms accepted on its \
                         page, by the token's account",
                    )
                } else {
                    error.with_help(
                        "no Hub token (`HF_TOKEN`, or `hf auth login`): a gated repo needs one, \
                         its terms accepted on its page",
                    )
                }
            }
            None => BunsenError::from_cause(category, failure),
        }
    }
}

/// Streams `url` to `dest`, checked against `sha256` when one is given,
/// reporting to `observers`.
///
/// The bytes are hashed as they land, in `<dest>.partial`
/// ([`partial_path`](super::partial_path)), and renamed into place only once
/// they check out. A pinned file (`Some`) must match its digest; every file
/// must match the `Content-Length` when the server sent one. Nothing is left at
/// `dest` or beside it when either check fails, so an interrupted or corrupt
/// transfer never leaves a trusted-looking file at `dest`.
///
/// The transfer is reported to every observer: `begin` once the response
/// headers are in (which is when the length is known), `position` as bytes
/// land, and `finish` with the outcome. A request that fails before a
/// response body, unanswered or with an error status, is an error with no
/// transfer reported.
///
/// This is the one place bunsen reaches the network at run time; it is
/// behind the `fetch` feature. Most callers reach it through
/// [`BunsenDiskCache`](super::BunsenDiskCache), which brings its own
/// observers.
///
/// # Errors
/// - A failure of the network side has a [`FetchFailure`] cause, which picks
///   the category: [`Absent`](BunsenErrorCategory::Absent) for an HTTP 401,
///   403, 404 or 410; [`Transient`](BunsenErrorCategory::Transient) for a
///   transport failure, a short transfer, or an HTTP 408, 429 or 5xx;
///   [`Mismatch`](BunsenErrorCategory::Mismatch) for a digest mismatch
///   ([`FetchFailure::Digest`]; nothing is left at `dest`);
///   [`Malformed`](BunsenErrorCategory::Malformed) for any other status.
/// - A failure of the local disk is sorted by its `io::Error` and names the
///   local path (see [`sys_at`](crate::errors::sys_at)): usually
///   [`Sys`](BunsenErrorCategory::Sys).
/// - [`Constraint`](BunsenErrorCategory::Constraint) if `dest` is not a file
///   path, or `url` is not a URL.
pub fn fetch_file(
    url: &str,
    dest: &Path,
    sha256: Option<&str>,
    observers: &[Arc<dyn TransferObserver>],
) -> BunsenResult<()> {
    bunsen_fetch::fetch_file(url, dest, sha256, observers).map_err(fetch_error)
}

/// [`fetch_file`] with a required digest.
///
/// # Errors
/// As [`fetch_file`].
pub fn fetch_verified(
    url: &str,
    dest: &Path,
    sha256: &str,
    observers: &[Arc<dyn TransferObserver>],
) -> BunsenResult<()> {
    fetch_file(url, dest, Some(sha256), observers)
}

/// The first `len` bytes of `url`, or all of it when it is shorter, by a
/// range request: a file's header, read before the file is fetched. Nothing
/// is written, and no observer is told.
///
/// # Errors
/// As [`fetch_file`], for the network side and a bad URL.
pub fn fetch_prefix(
    url: &str,
    len: u64,
) -> BunsenResult<Vec<u8>> {
    bunsen_fetch::fetch_prefix(url, len).map_err(fetch_error)
}

/// A `bunsen_fetch` failure, sorted into bunsen's kinds: the network side
/// through [`FetchFailure`], the local disk through
/// [`sys_at`](crate::errors::sys_at).
pub(crate) fn fetch_error(e: bunsen_fetch::FetchError) -> BunsenError {
    use bunsen_fetch::{
        FetchError,
        FetchFailure as Leaf,
    };
    match e {
        FetchError::Failure(Leaf::Status {
            url,
            status,
            retry_after,
        }) => FetchFailure::Status {
            url,
            status,
            retry_after,
        }
        .into(),
        FetchError::Failure(Leaf::Transport { url, source }) => {
            FetchFailure::Transport { url, source }.into()
        }
        FetchError::Failure(Leaf::ShortTransfer {
            url,
            received,
            expected,
        }) => FetchFailure::ShortTransfer {
            url,
            received,
            expected,
        }
        .into(),
        FetchError::Failure(Leaf::Digest {
            url,
            dest,
            expected,
            found,
        }) => FetchFailure::Digest(DigestMismatch::new(
            dest.display().to_string(),
            DigestOrigin::Download { url },
            expected,
            found,
        ))
        .into(),
        FetchError::Io(io) => io_at(io),
        FetchError::NotAFilePath(dest) => {
            BunsenError::constraint(format!("{}: not a file path", dest.display()))
        }
        FetchError::BadUrl { url, source } => {
            BunsenError::constraint(format!("{url}: not a URL")).with_cause(source)
        }
        other => BunsenError::malformed(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::Path,
    };

    use super::*;
    use crate::{
        data::cache::{
            partial_path,
            testing::{
                ABC_SHA256,
                CacheProgressEvent,
                RecordingObserver,
                refused_url,
                serve_once,
                serve_once_declaring,
                serve_ranges,
                serve_status,
            },
        },
        errors::testing::{
            ErrorMatcher,
            predicate,
        },
    };

    fn observers(observer: &Arc<RecordingObserver>) -> Vec<Arc<dyn TransferObserver>> {
        vec![observer.clone()]
    }

    /// Each status picks its category; a lookup status keeps the failure
    /// under its `LookupError`, where `find` still reaches it.
    #[test]
    fn test_fetch_failure_categories() {
        use BunsenErrorCategory::*;
        let status = |status: u16| {
            BunsenError::from(FetchFailure::Status {
                url: "https://h.example/f".to_string(),
                status,
                retry_after: None,
            })
        };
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
            assert_eq!(status(code).category(), category, "{code}");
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
                .assert(&status(code));
        }

        // A Hub refusal advises what a gated repo needs, token or not, as
        // help, not a frame; another host's says nothing of the Hub, nor does
        // a Hub 404.
        let hub = |code: u16| {
            BunsenError::from(FetchFailure::Status {
                url: "https://huggingface.co/datasets/o/r/resolve/main/f".to_string(),
                status: code,
                retry_after: None,
            })
        };
        for code in [401, 403] {
            let hub = hub(code);
            assert_eq!(hub.category(), Absent);
            assert!(hub.frames().is_empty(), "{hub:#}");
            assert_eq!(hub.help().len(), 1, "{hub:#}");
            assert!(hub.help()[0].contains("a gated repo"), "{hub:#}");
            assert!(!format!("{:#}", status(code)).contains("gated"), "{code}");
        }
        assert!(hub(404).help().is_empty());

        let short = BunsenError::from(FetchFailure::ShortTransfer {
            url: "u".to_string(),
            received: 3,
            expected: 10,
        });
        assert_eq!(short.category(), Transient);
        assert_eq!(short.to_string(), "u: short transfer, 3 of 10 bytes");

        let digest = BunsenError::from(FetchFailure::Digest(DigestMismatch::new(
            "f",
            DigestOrigin::Download {
                url: "u".to_string(),
            },
            "aa",
            "bb",
        )));
        assert_eq!(digest.category(), Mismatch);
        assert_eq!(digest.find::<FetchFailure>().unwrap().url(), "u");
    }

    /// The bytes land at `dest`, the `.partial` is gone, and the observer saw
    /// the whole transfer: the URL, the destination and the length in
    /// `begin`, the count as it landed, `Complete` at the end.
    #[test]
    fn test_fetch_verified_streams_hashes_and_reports() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("weights").join("abc.bin");
        let url = serve_once("abc.bin", b"abc");
        let observer = Arc::new(RecordingObserver::default());

        fetch_verified(&url, &dest, ABC_SHA256, &observers(&observer)).unwrap();

        assert_eq!(fs::read(&dest).unwrap(), b"abc");
        assert!(!partial_path(&dest).exists());
        let events = observer.events();
        assert_eq!(
            events.first(),
            Some(&CacheProgressEvent::Begin {
                source: url.clone(),
                dest: dest.clone(),
                total: Some(3),
            })
        );
        assert!(events.contains(&CacheProgressEvent::Position(3)));
        assert_eq!(events.last(), Some(&CacheProgressEvent::Finish(Ok(()))));
    }

    /// A digest mismatch is a `Mismatch` with a download-origin digest
    /// cause, leaves nothing at `dest` or beside it, and the observer sees the
    /// failure with the reason.
    #[test]
    fn test_fetch_verified_rejects_a_mismatch_and_leaves_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("abc.bin");
        let url = serve_once("abc.bin", b"abd");
        let observer = Arc::new(RecordingObserver::default());

        let result = fetch_verified(&url, &dest, ABC_SHA256, &observers(&observer));

        let origin = DigestOrigin::Download { url: url.clone() };
        ErrorMatcher::mismatch()
            .cause(predicate(
                "a digest failure from the URL",
                move |f: &FetchFailure| matches!(f, FetchFailure::Digest(m) if m.origin == origin),
            ))
            .assert_err(&result);
        assert!(!dest.exists());
        assert!(!partial_path(&dest).exists());
        match observer.events().last() {
            Some(CacheProgressEvent::Finish(Err(message))) => {
                assert!(message.contains("sha256 is"), "{message}");
                assert!(message.contains(ABC_SHA256), "{message}");
            }
            other => panic!("expected a failed finish, got {other:?}"),
        }
    }

    /// No response at all is `Transient`, a transport failure, and no
    /// transfer is reported: there was nothing to begin.
    #[test]
    fn test_fetch_verified_without_a_response_reports_no_transfer() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("gone.bin");
        let url = refused_url("gone.bin");
        let observer = Arc::new(RecordingObserver::default());

        let result = fetch_verified(&url, &dest, ABC_SHA256, &observers(&observer));

        ErrorMatcher::transient()
            .cause(predicate("a transport failure", |f: &FetchFailure| {
                matches!(f, FetchFailure::Transport { .. })
            }))
            .assert_err(&result);
        assert!(observer.events().is_empty());
        assert!(!dest.exists());
    }

    /// A destination that is not a file path is refused as `Constraint` before
    /// any transfer starts.
    #[test]
    fn test_fetch_verified_rejects_a_non_file_dest() {
        let observer = Arc::new(RecordingObserver::default());
        let result = fetch_verified(
            "http://127.0.0.1:1/never",
            Path::new("/"),
            ABC_SHA256,
            &observers(&observer),
        );
        ErrorMatcher::constraint()
            .message_contains("not a file path")
            .assert_err(&result);
        assert!(observer.events().is_empty());
    }

    /// An unpinned file lands on the strength of its length alone, and the
    /// observer sees the same transfer a pinned one gets.
    #[test]
    fn test_fetch_file_unpinned_lands_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("abc.bin");
        let url = serve_once("abc.bin", b"abc");
        let observer = Arc::new(RecordingObserver::default());

        fetch_file(&url, &dest, None, &observers(&observer)).unwrap();

        assert_eq!(fs::read(&dest).unwrap(), b"abc");
        assert!(!partial_path(&dest).exists());
        assert_eq!(
            observer.events().last(),
            Some(&CacheProgressEvent::Finish(Ok(())))
        );
    }

    /// A 404 is an `Absent` of the URL, with the status underneath, and the
    /// slot the file would have landed in is not created for it.
    #[test]
    fn test_fetch_file_names_the_url_on_an_error_status() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("slot").join("missing.bin");
        let url = serve_status("missing.bin", 404);

        let result = fetch_file(&url, &dest, None, &[]);

        let key = url.clone();
        ErrorMatcher::absent()
            .message_eq(&format!("{url}: not found"))
            .cause(predicate("a missing URL", move |l: &LookupError| {
                l.problem == LookupProblem::Missing && l.key == key
            }))
            .cause(predicate("status 404", |f: &FetchFailure| {
                matches!(f, FetchFailure::Status { status: 404, .. })
            }))
            .assert_err(&result);
        assert!(!dest.parent().unwrap().exists(), "no empty slot is left");
    }

    /// A transfer cut off short of its `Content-Length` is `Transient`,
    /// leaves nothing behind, and the observer sees it fail.
    #[test]
    fn test_fetch_file_rejects_a_short_transfer() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("abc.bin");
        let url = serve_once_declaring("abc.bin", b"abc", 10);
        let observer = Arc::new(RecordingObserver::default());

        let result = fetch_file(&url, &dest, None, &observers(&observer));

        ErrorMatcher::transient()
            .has_cause::<FetchFailure>()
            .assert_err(&result);
        assert!(!dest.exists());
        assert!(!partial_path(&dest).exists());
        assert!(matches!(
            observer.events().last(),
            Some(CacheProgressEvent::Finish(Err(_)))
        ));
    }

    /// A prefix is the file's first bytes; a missing file is an `Absent`.
    #[test]
    fn test_fetch_prefix() {
        let url = serve_ranges("f.bin", b"abcdef", 1);
        assert_eq!(fetch_prefix(&url, 4).unwrap(), b"abcd");
        ErrorMatcher::absent().assert_err(&fetch_prefix(&serve_status("f.bin", 404), 4));
    }
}
