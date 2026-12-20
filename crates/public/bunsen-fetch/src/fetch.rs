//! Fetch: a URL streamed to disk, hashed as it lands.
use std::{
    fs,
    io::{
        self,
        Read,
        Write,
    },
    path::Path,
    sync::Arc,
    time::Duration,
};

use bunsen_errors::{
    BunsenError,
    BunsenResult,
    DigestMismatch,
    DigestOrigin,
    sys_at,
};

use crate::{
    FetchFailure,
    HashingReader,
    TransferDesc,
    TransferObserver,
    TransferOutcome,
    TransferProgress,
    TransferProgressStack,
    hub_authorization,
    partial_path,
    sha256_of_reader,
};

/// Streams `url` to `dest`, checked against `sha256` when one is given,
/// reporting to `observers`.
///
/// The bytes are hashed as they land, in `<dest>.partial`
/// ([`partial_path`]), and renamed into place only once they check out. A
/// pinned file (`Some`) must match its digest; every file must match the
/// `Content-Length` when the server sent one. Nothing is left at `dest` or
/// beside it when either check fails, so an interrupted or corrupt transfer
/// never leaves a trusted-looking file at `dest`.
///
/// The transfer is reported to every observer: `begin` once the response
/// headers are in (which is when the length is known), `position` as bytes
/// land, and `finish` with the outcome. A request that fails before a
/// response body, unanswered or with an error status, is an error with no
/// transfer reported.
///
/// # Errors
/// - A failure of the network side has a [`FetchFailure`] cause, which picks
///   the category (see [`FetchFailure::into_error`]):
///   [`Absent`](bunsen_errors::BunsenErrorCategory::Absent) for an HTTP 401,
///   403, 404 or 410;
///   [`Transient`](bunsen_errors::BunsenErrorCategory::Transient) for a
///   transport failure, a short transfer, or an HTTP 408, 429 or 5xx;
///   [`Mismatch`](bunsen_errors::BunsenErrorCategory::Mismatch) for a digest
///   mismatch ([`FetchFailure::Digest`]; nothing is left at `dest`);
///   [`Malformed`](bunsen_errors::BunsenErrorCategory::Malformed) for any other
///   status.
/// - A failure of the local disk is sorted by its `io::Error` and names the
///   local path (see [`sys_at`]): usually
///   [`Sys`](bunsen_errors::BunsenErrorCategory::Sys).
/// - [`Constraint`](bunsen_errors::BunsenErrorCategory::Constraint) if `dest`
///   is not a file path, or `url` is not a URL.
pub fn fetch_file(
    url: &str,
    dest: &Path,
    sha256: Option<&str>,
    observers: &[Arc<dyn TransferObserver>],
) -> BunsenResult<()> {
    let (Some(parent), Some(_)) = (dest.parent(), dest.file_name()) else {
        return Err(BunsenError::constraint(format!(
            "{}: not a file path",
            dest.display()
        )));
    };
    // The request first, the slot second: a URL that answers with an error
    // status (a repo that is not there) leaves no directory behind.
    let mut response = get(url, None)?;
    let total = response.body().content_length();
    fs::create_dir_all(parent).map_err(sys_at("create directory", parent))?;
    let partial = partial_path(dest);
    let progress = TransferProgressStack::begin(
        observers,
        &TransferDesc {
            source: url,
            dest,
            total,
        },
    );
    let fail = |e: BunsenError| {
        let _ = fs::remove_file(&partial);
        progress.finish(TransferOutcome::Failed(&e.to_string()));
        e
    };

    let mut reader = HashingReader::new(ProgressReader::new(
        response.body_mut().as_reader(),
        &progress,
    ));
    let received = copy_body(&mut reader, &partial, url).map_err(fail)?;
    if let Some(expected) = total
        && expected != received
    {
        return Err(fail(
            FetchFailure::ShortTransfer {
                url: url.to_string(),
                received,
                expected,
            }
            .into_error(),
        ));
    }

    let found = reader.hex_digest();
    if let Some(expected) = sha256
        && expected != found
    {
        return Err(fail(
            FetchFailure::Digest(DigestMismatch::new(
                dest.display().to_string(),
                DigestOrigin::Download {
                    url: url.to_string(),
                },
                expected,
                found,
            ))
            .into_error(),
        ));
    }

    if let Err(e) = fs::rename(&partial, dest) {
        return Err(fail(sys_at("rename", &partial)(e)));
    }
    progress.finish(TransferOutcome::Complete);
    Ok(())
}

/// The first `len` bytes of `url`, or all of it when it is shorter: what a
/// reader of a file's header asks for before fetching the whole file.
///
/// The request asks for the range `bytes=0-{len - 1}`. A server that
/// honours it answers `206` with those bytes; one that ignores it answers
/// `200` with the whole body, of which only `len` bytes are read before the
/// connection is dropped. Nothing is written to disk and no observer is
/// told: a prefix is a few kilobytes.
///
/// # Errors
/// As [`fetch_file`], for the network side and a bad URL.
pub fn fetch_prefix(
    url: &str,
    len: u64,
) -> BunsenResult<Vec<u8>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let mut response = get(url, Some(len))?;
    let mut prefix = Vec::new();
    response
        .body_mut()
        .as_reader()
        .take(len)
        .read_to_end(&mut prefix)
        .map_err(|e| {
            FetchFailure::Transport {
                url: url.to_string(),
                source: Arc::new(ureq::Error::from(e)),
            }
            .into_error()
        })?;
    Ok(prefix)
}

/// One page of a paged API (the Hub's tree listing): the body of `url`, up
/// to `limit` bytes, and the URL of the next page when the response links
/// one (`Link: <…>; rel="next"`, [`next_link`]). Nothing is written to disk
/// and no observer is told: a page is a listing, not a file.
///
/// # Errors
/// As [`fetch_file`], for the network side and a bad URL; a body over
/// `limit` is a [`FetchFailure::Transport`].
pub fn fetch_page(
    url: &str,
    limit: u64,
) -> BunsenResult<(Vec<u8>, Option<String>)> {
    let mut response = get(url, None)?;
    let next = response
        .headers()
        .get("link")
        .and_then(|l| l.to_str().ok())
        .and_then(next_link);
    let body = response
        .body_mut()
        .with_config()
        .limit(limit)
        .read_to_vec()
        .map_err(|e| {
            FetchFailure::Transport {
                url: url.to_string(),
                source: Arc::new(e),
            }
            .into_error()
        })?;
    Ok((body, next))
}

/// Every page of `url`, in order: [`fetch_page`], then each page its
/// response links next.
///
/// # Errors
/// As [`fetch_page`], for the first page that fails.
pub fn fetch_pages(
    url: &str,
    limit: u64,
) -> BunsenResult<Vec<Vec<u8>>> {
    let mut pages = Vec::new();
    let mut next = Some(url.to_string());
    while let Some(url) = next {
        let (body, link) = fetch_page(&url, limit)?;
        pages.push(body);
        next = link;
    }
    Ok(pages)
}

/// The size of what is at `url`, from a `HEAD`'s `Content-Length`, when the
/// server says. The response is asked for uncompressed: a compressed
/// response's length is not the file's.
///
/// # Errors
/// As [`fetch_file`], for the network side and a bad URL.
pub fn fetch_size(url: &str) -> BunsenResult<Option<u64>> {
    let request = ureq::head(url).header("Accept-Encoding", "identity");
    let response = send(request, url)?;
    Ok(response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse().ok()))
}

/// The lowercase hex SHA-256 of what is at `url`, streamed: nothing is
/// written to disk or held whole.
///
/// # Errors
/// As [`fetch_file`], for the network side and a bad URL; a body that breaks
/// off is a [`FetchFailure::Transport`].
pub fn fetch_sha256(url: &str) -> BunsenResult<String> {
    let mut response = get(url, None)?;
    sha256_of_reader(response.body_mut().as_reader()).map_err(|e| {
        FetchFailure::Transport {
            url: url.to_string(),
            source: Arc::new(ureq::Error::from(e)),
        }
        .into_error()
    })
}

/// The `rel="next"` target of a `Link` header's value, if it has one.
pub fn next_link(link: &str) -> Option<String> {
    link.split(',').find_map(|part| {
        let (target, params) = part.split_once(';')?;
        params.contains("rel=\"next\"").then(|| {
            target
                .trim()
                .trim_start_matches('<')
                .trim_end_matches('>')
                .to_string()
        })
    })
}

/// A `GET` of `url`, of its first `prefix` bytes when set, up to its
/// response headers: an error status is a [`FetchFailure::Status`]. A Hub
/// URL carries the user's token ([`hub_authorization`]).
fn get(
    url: &str,
    prefix: Option<u64>,
) -> BunsenResult<ureq::http::Response<ureq::Body>> {
    let mut request = ureq::get(url);
    if let Some(len) = prefix {
        request = request.header("Range", format!("bytes=0-{}", len - 1));
    }
    send(request, url)
}

/// Sends `request` for `url`, up to its response headers: an error status
/// is a [`FetchFailure::Status`]. A Hub URL carries the user's token
/// ([`hub_authorization`]).
fn send(
    mut request: ureq::RequestBuilder<ureq::typestate::WithoutBody>,
    url: &str,
) -> BunsenResult<ureq::http::Response<ureq::Body>> {
    // The user's token, to the Hub alone; dropped on any redirect.
    if let Some(authorization) = hub_authorization(url) {
        request = request.header("Authorization", authorization);
    }
    let response = match request.config().http_status_as_error(false).build().call() {
        Ok(response) => response,
        Err(source @ ureq::Error::BadUri(_)) => {
            return Err(BunsenError::constraint(format!("{url}: not a URL")).with_cause(source));
        }
        Err(e) => {
            return Err(FetchFailure::Transport {
                url: url.to_string(),
                source: Arc::new(e),
            }
            .into_error());
        }
    };
    let status = response.status().as_u16();
    if status >= 400 {
        let retry_after = response
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(Duration::from_secs);
        return Err(FetchFailure::Status {
            url: url.to_string(),
            status,
            retry_after,
        }
        .into_error());
    }
    Ok(response)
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

/// Copies the response body from `reader` into a new file at `partial`, and
/// syncs it; the byte count. A read failure is the network side, a create,
/// write or sync the local disk.
fn copy_body(
    reader: &mut impl Read,
    partial: &Path,
    url: &str,
) -> BunsenResult<u64> {
    let mut file = fs::File::create(partial).map_err(sys_at("create", partial))?;
    let mut buf = vec![0u8; 64 * 1024];
    let mut received = 0u64;
    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(FetchFailure::Transport {
                    url: url.to_string(),
                    source: Arc::new(ureq::Error::from(e)),
                }
                .into_error());
            }
        };
        file.write_all(&buf[..n])
            .map_err(sys_at("write", partial))?;
        received += n as u64;
    }
    file.sync_all().map_err(sys_at("sync", partial))?;
    Ok(received)
}

/// A reader that reports its running byte count to a transfer's sink.
struct ProgressReader<'a, R> {
    inner: R,
    position: u64,
    progress: &'a dyn TransferProgress,
}

impl<'a, R: Read> ProgressReader<'a, R> {
    fn new(
        inner: R,
        progress: &'a dyn TransferProgress,
    ) -> Self {
        Self {
            inner,
            position: 0,
            progress,
        }
    }
}

impl<R: Read> Read for ProgressReader<'_, R> {
    fn read(
        &mut self,
        buf: &mut [u8],
    ) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.position += n as u64;
        self.progress.position(self.position);
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use bunsen_errors::{
        LookupError,
        LookupProblem,
        testing::{
            ErrorMatcher,
            predicate,
        },
    };

    use super::*;
    use crate::testing::{
        ABC_SHA256,
        CacheProgressEvent,
        RecordingObserver,
        refused_url,
        serve_once,
        serve_once_declaring,
        serve_pages,
        serve_ranges,
        serve_status,
    };

    fn observers(observer: &Arc<RecordingObserver>) -> Vec<Arc<dyn TransferObserver>> {
        vec![observer.clone()]
    }

    /// The bytes land at `dest`, the `.partial` is gone, and the observer saw
    /// the whole transfer: the URL, the destination and the length in
    /// `begin`, the count as it landed, `Complete` at the end.
    #[test]
    fn test_fetch_verified_streams_hashes_and_reports() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("sub").join("abc.bin");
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
    /// cause, leaves nothing at `dest` or beside it, and the observer sees
    /// the failure with the reason.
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

    /// A destination that is not a file path is refused as `Constraint`
    /// before any transfer starts; so is a URL that is not one.
    #[test]
    fn test_fetch_verified_rejects_bad_arguments() {
        let observer = Arc::new(RecordingObserver::default());
        let result = fetch_verified(
            "http://127.0.0.1:1/never",
            Path::new("/"),
            ABC_SHA256,
            &observers(&observer),
        );
        ErrorMatcher::constraint()
            .message_eq("/: not a file path")
            .assert_err(&result);
        assert!(observer.events().is_empty());

        let dir = tempfile::tempdir().unwrap();
        ErrorMatcher::constraint()
            .message_eq("ftp://h/x: not a URL")
            .assert_err(&fetch_file("ftp://h/x", &dir.path().join("x"), None, &[]));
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

    /// A transfer cut off short of its `Content-Length` is `Transient` (a
    /// short transfer, or a transport failure where the client sees the
    /// body break first), leaves nothing behind, and the observer sees it
    /// fail.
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

    /// A local-disk failure is sorted by its `io::Error` and names the path,
    /// not the URL: here the slot's directory cannot be made under a file.
    #[test]
    fn test_fetch_file_sorts_a_disk_failure() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("file");
        fs::write(&file, b"").unwrap();
        let dest: PathBuf = file.join("abc.bin");

        let result = fetch_file(&serve_once("abc.bin", b"abc"), &dest, None, &[]);

        ErrorMatcher::new()
            .message_contains(&format!("create directory {}", file.display()))
            .assert_err(&result);
        assert!(result.unwrap_err().find::<FetchFailure>().is_none());
    }

    /// A prefix is the file's first bytes, whether the server honours the
    /// range or sends the whole file; all of a shorter file; nothing,
    /// without a request, for none.
    #[test]
    fn test_fetch_prefix() {
        let url = serve_ranges("f.bin", b"abcdefgh", 2);
        assert_eq!(fetch_prefix(&url, 3).unwrap(), b"abc");
        assert_eq!(fetch_prefix(&url, 64).unwrap(), b"abcdefgh");
        let url = serve_once("f.bin", b"abcdefgh");
        assert_eq!(fetch_prefix(&url, 3).unwrap(), b"abc");
        assert!(fetch_prefix(&refused_url("f.bin"), 0).unwrap().is_empty());

        ErrorMatcher::absent()
            .cause(predicate("status 404", |f: &FetchFailure| {
                matches!(f, FetchFailure::Status { status: 404, .. })
            }))
            .assert_err(&fetch_prefix(&serve_status("f.bin", 404), 3));
        ErrorMatcher::transient()
            .cause(predicate("a transport failure", |f: &FetchFailure| {
                matches!(f, FetchFailure::Transport { .. })
            }))
            .assert_err(&fetch_prefix(&refused_url("f.bin"), 3));
    }

    /// The pages of a paged listing are read in order, each linking the
    /// next; a page over the limit fails.
    #[test]
    fn test_fetch_pages_follows_next_links() {
        static PAGES: [&[u8]; 3] = [b"[1]", b"[2]", b"[3]"];
        let pages = fetch_pages(&serve_pages("tree", &PAGES), 1 << 10).unwrap();
        assert_eq!(pages, [b"[1]".to_vec(), b"[2]".to_vec(), b"[3]".to_vec()]);

        ErrorMatcher::transient()
            .cause(predicate("a transport failure", |f: &FetchFailure| {
                matches!(f, FetchFailure::Transport { .. })
            }))
            .assert_err(&fetch_page(&serve_once("big", b"abcdef"), 3));
    }

    /// A file's size from a `HEAD`, and its digest streamed from a `GET`.
    #[test]
    fn test_fetch_size_and_sha256() {
        assert_eq!(fetch_size(&serve_once("abc", b"abc")).unwrap(), Some(3));
        assert_eq!(
            fetch_sha256(&serve_once("abc", b"abc")).unwrap(),
            ABC_SHA256
        );
        ErrorMatcher::absent()
            .cause(predicate("status 404", |f: &FetchFailure| {
                matches!(f, FetchFailure::Status { status: 404, .. })
            }))
            .assert_err(&fetch_size(&serve_status("gone", 404)));
    }

    /// A `Link` header's `rel="next"` target, among others or alone.
    #[test]
    fn test_next_link() {
        assert_eq!(
            next_link(r#"<https://h/a?cursor=x>; rel="next""#).as_deref(),
            Some("https://h/a?cursor=x")
        );
        assert_eq!(
            next_link(r#"<https://h/p>; rel="prev", <https://h/n>; rel="next""#).as_deref(),
            Some("https://h/n")
        );
        assert_eq!(next_link(r#"<https://h/p>; rel="prev""#), None);
    }
}
