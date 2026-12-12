//! Transfer observers: who is told as a file moves into place.

use std::{
    fmt,
    path::Path,
    sync::Arc,
};

/// One transfer, as an observer first sees it.
#[derive(Clone, Copy, Debug)]
pub struct TransferDesc<'a> {
    /// What is being read: a URL, or a path for a local copy.
    pub source: &'a str,

    /// Where it lands.
    pub dest: &'a Path,

    /// Bytes expected, when the source says.
    pub total: Option<u64>,
}

/// How a transfer ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferOutcome<'a> {
    /// The file is at its destination.
    Complete,

    /// The transfer stopped short; the message says why.
    Failed(&'a str),
}

/// One transfer's sink.
///
/// Every method takes `&self`: the sink this wraps (an `indicatif` bar) is
/// interior-mutable, and a handle may be shared across threads. An
/// implementation that needs `&mut` owns its own lock.
pub trait TransferProgress: Send + Sync {
    /// Bytes landed so far, as an absolute count.
    fn position(
        &self,
        bytes: u64,
    );

    /// The transfer is over. Called once.
    fn finish(
        &self,
        outcome: TransferOutcome<'_>,
    );
}

/// Watches transfers: bunsen's disk cache carries a stack of them on its
/// options.
///
/// A transfer is one file moving into place: a download today, and a copy or
/// a verification pass later. An observer watches without taking part.
/// Every observer in a stack is told about every transfer, in registration
/// order.
///
/// The shape is a factory plus a per-transfer handle, because a progress
/// bar has a lifetime: it is created with a length, advanced, and then
/// finished or abandoned. [`begin`](Self::begin) hands out one
/// [`TransferProgress`] per transfer, and a [`TransferProgressStack`] holds
/// the handles one transfer got from every observer and fans out to them.
pub trait TransferObserver: Send + Sync + fmt::Debug {
    /// Called as a transfer starts; returns the sink for that transfer.
    fn begin(
        &self,
        desc: &TransferDesc<'_>,
    ) -> Box<dyn TransferProgress>;
}

/// The observer stack: every observer sees every transfer, in this order.
pub type TransferObservers = Vec<Arc<dyn TransferObserver>>;

/// The handles one transfer got from every observer in a stack.
///
/// [`position`](TransferProgress::position) and
/// [`finish`](TransferProgress::finish) fan out to each handle, in the order
/// the observers were registered.
pub struct TransferProgressStack {
    handles: Vec<Box<dyn TransferProgress>>,
}

impl TransferProgressStack {
    /// Begins one transfer on every observer.
    pub fn begin(
        observers: &[Arc<dyn TransferObserver>],
        desc: &TransferDesc<'_>,
    ) -> Self {
        Self {
            handles: observers.iter().map(|o| o.begin(desc)).collect(),
        }
    }

    /// How many handles this transfer has: one per observer.
    pub fn len(&self) -> usize {
        self.handles.len()
    }

    /// `true` when no observer is watching.
    pub fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }
}

impl fmt::Debug for TransferProgressStack {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        f.debug_struct("TransferProgressStack")
            .field("handles", &self.handles.len())
            .finish()
    }
}

impl TransferProgress for TransferProgressStack {
    fn position(
        &self,
        bytes: u64,
    ) {
        for handle in &self.handles {
            handle.position(bytes);
        }
    }

    fn finish(
        &self,
        outcome: TransferOutcome<'_>,
    ) {
        for handle in &self.handles {
            handle.finish(outcome);
        }
    }
}

/// Test support: an observer that records what it sees, loopback HTTP
/// servers, and a known digest. For this crate's tests and bunsen's.
#[cfg(any(test, feature = "testing"))]
pub mod testing {
    use std::{
        path::PathBuf,
        sync::{
            Arc,
            Mutex,
            PoisonError,
        },
    };

    use super::{
        TransferDesc,
        TransferObserver,
        TransferOutcome,
        TransferProgress,
    };

    /// SHA-256 of the three bytes `abc`, from FIPS 180-4's examples.
    pub const ABC_SHA256: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    /// Loopback HTTP servers for the fetch tests.
    #[cfg(feature = "fetch")]
    mod server {
        use std::{
            io::{
                Read,
                Write,
            },
            net::TcpListener,
            thread,
        };

        /// Serves one HTTP/1.1 `200` with `body` on a loopback port, once, and
        /// returns the URL for `name`.
        pub fn serve_once(
            name: &str,
            body: &'static [u8],
        ) -> String {
            serve(name, body, body.len(), 0, 1, 200)
        }

        /// Answers one connection with `status` and no body: a repo that is
        /// not there (`404`), or one the hub will not show an anonymous
        /// caller (`401`).
        pub fn serve_status(
            name: &str,
            status: u16,
        ) -> String {
            serve(name, b"", 0, 0, 1, status)
        }

        /// [`serve_once`] for `n` connections, each given the same `body`.
        pub fn serve_n(
            name: &str,
            body: &'static [u8],
            n: usize,
        ) -> String {
            serve(name, body, body.len(), 0, n, 200)
        }

        /// Drops the first `failures` connections without a byte, then serves
        /// one: a mirror that comes good on a retry.
        pub fn serve_flaky(
            name: &str,
            body: &'static [u8],
            failures: usize,
        ) -> String {
            serve(name, body, body.len(), failures, 1, 200)
        }

        /// [`serve_n`], honouring a `Range: bytes=a-b` request with a `206`
        /// of those bytes: a hub that serves a file's header alone.
        pub fn serve_ranges(
            name: &str,
            body: &'static [u8],
            n: usize,
        ) -> String {
            serve_with(name, body, body.len(), 0, n, 200, true)
        }

        /// Serves `pages` in order, one connection each, every page but the
        /// last linking the next (`Link: <…>; rel="next"`), and returns the
        /// first page's URL, for `name`: a paged listing.
        pub fn serve_pages(
            name: &str,
            pages: &'static [&'static [u8]],
        ) -> String {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let base = format!("http://{}/{name}", listener.local_addr().unwrap());
            let url = base.clone();
            thread::spawn(move || {
                for (i, page) in pages.iter().enumerate() {
                    let (mut stream, _) = listener.accept().unwrap();
                    let mut head = Vec::new();
                    let mut buf = [0u8; 4096];
                    while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                        let read = stream.read(&mut buf).unwrap();
                        if read == 0 {
                            break;
                        }
                        head.extend_from_slice(&buf[..read]);
                    }
                    let link = if i + 1 < pages.len() {
                        format!("Link: <{base}?page={}>; rel=\"next\"\r\n", i + 1)
                    } else {
                        String::new()
                    };
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n{link}Connection: close\r\n\r\n",
                        page.len()
                    );
                    stream.write_all(response.as_bytes()).unwrap();
                    let _ = stream.write_all(page);
                    let _ = stream.flush();
                }
            });
            url
        }

        /// A URL for `name` on a loopback port nothing listens on.
        pub fn refused_url(name: &str) -> String {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            drop(listener);
            format!("http://{addr}/{name}")
        }

        /// [`serve_once`], declaring `declared` bytes in `Content-Length`
        /// however long `body` is: a short body models a transfer cut off
        /// early.
        pub fn serve_once_declaring(
            name: &str,
            body: &'static [u8],
            declared: usize,
        ) -> String {
            serve(name, body, declared, 0, 1, 200)
        }

        fn serve(
            name: &str,
            body: &'static [u8],
            declared: usize,
            failures: usize,
            n: usize,
            status: u16,
        ) -> String {
            serve_with(name, body, declared, failures, n, status, false)
        }

        /// The server behind the helpers above: drops `failures` connections,
        /// then answers `n` with `status`, declaring `declared` bytes and
        /// sending `body`; with `ranges`, a request for a range is answered
        /// `206` with that slice of `body`.
        fn serve_with(
            name: &str,
            body: &'static [u8],
            declared: usize,
            failures: usize,
            n: usize,
            status: u16,
            ranges: bool,
        ) -> String {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}/{name}", listener.local_addr().unwrap());
            thread::spawn(move || {
                for _ in 0..failures {
                    let (stream, _) = listener.accept().unwrap();
                    drop(stream);
                }
                for _ in 0..n {
                    let (mut stream, _) = listener.accept().unwrap();
                    // Read the request head; a GET carries no body.
                    let mut head = Vec::new();
                    let mut buf = [0u8; 4096];
                    loop {
                        let read = stream.read(&mut buf).unwrap();
                        if read == 0 {
                            break;
                        }
                        head.extend_from_slice(&buf[..read]);
                        if head.windows(4).any(|w| w == b"\r\n\r\n") {
                            break;
                        }
                    }
                    let range = ranges.then(|| requested_range(&head, body.len())).flatten();
                    let (status, declared, body) = match range {
                        Some((from, to)) => (206, to - from, &body[from..to]),
                        None => (status, declared, body),
                    };
                    let reason = match status {
                        200 => "OK",
                        206 => "Partial Content",
                        401 => "Unauthorized",
                        404 => "Not Found",
                        _ => "Status",
                    };
                    let response = format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Length: {declared}\r\nConnection: close\r\n\r\n"
                    );
                    stream.write_all(response.as_bytes()).unwrap();
                    // A client that has read what it asked for may hang up.
                    let _ = stream.write_all(body);
                    let _ = stream.flush();
                }
            });
            url
        }

        /// The `[from, to)` a request head's `Range: bytes=a-b` asks for,
        /// clipped to `len`.
        fn requested_range(
            head: &[u8],
            len: usize,
        ) -> Option<(usize, usize)> {
            let head = String::from_utf8_lossy(head).to_ascii_lowercase();
            let spec = head
                .lines()
                .find_map(|l| l.strip_prefix("range: bytes="))?
                .trim()
                .to_string();
            let (a, b) = spec.split_once('-')?;
            let from: usize = a.parse().ok()?;
            let to = b.parse::<usize>().ok()?.saturating_add(1).min(len);
            (from < to).then_some((from, to))
        }
    }
    #[cfg(feature = "fetch")]
    pub use server::*;

    /// One thing a [`RecordingObserver`] saw.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum CacheProgressEvent {
        /// A transfer began.
        Begin {
            source: String,
            dest: PathBuf,
            total: Option<u64>,
        },
        /// Bytes landed so far.
        Position(u64),
        /// The transfer ended: `Ok` for complete, `Err` with the message.
        Finish(Result<(), String>),
    }

    type Log = Arc<Mutex<Vec<CacheProgressEvent>>>;

    /// Records every event, across every transfer it is told about.
    #[derive(Debug, Default)]
    pub struct RecordingObserver {
        log: Log,
    }

    impl RecordingObserver {
        /// Everything seen so far, in order.
        pub fn events(&self) -> Vec<CacheProgressEvent> {
            self.log
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
        }
    }

    impl TransferObserver for RecordingObserver {
        fn begin(
            &self,
            desc: &TransferDesc<'_>,
        ) -> Box<dyn TransferProgress> {
            push(
                &self.log,
                CacheProgressEvent::Begin {
                    source: desc.source.to_string(),
                    dest: desc.dest.to_path_buf(),
                    total: desc.total,
                },
            );
            Box::new(RecordingHandle(self.log.clone()))
        }
    }

    struct RecordingHandle(Log);

    impl TransferProgress for RecordingHandle {
        fn position(
            &self,
            bytes: u64,
        ) {
            push(&self.0, CacheProgressEvent::Position(bytes));
        }

        fn finish(
            &self,
            outcome: TransferOutcome<'_>,
        ) {
            let outcome = match outcome {
                TransferOutcome::Complete => Ok(()),
                TransferOutcome::Failed(message) => Err(message.to_string()),
            };
            push(&self.0, CacheProgressEvent::Finish(outcome));
        }
    }

    fn push(
        log: &Log,
        event: CacheProgressEvent,
    ) {
        log.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(event);
    }
}

#[cfg(test)]
mod tests {
    use std::{
        path::Path,
        sync::{
            Arc,
            Mutex,
        },
    };

    use super::*;
    use crate::testing::{
        CacheProgressEvent,
        RecordingObserver,
    };

    /// Every observer gets its own handle, and every handle sees every
    /// event.
    #[test]
    fn test_stack_fans_out_to_every_observer() {
        let a = Arc::new(RecordingObserver::default());
        let b = Arc::new(RecordingObserver::default());
        let observers: Vec<Arc<dyn TransferObserver>> = vec![a.clone(), b.clone()];

        let desc = TransferDesc {
            source: "https://example.invalid/file.bin",
            dest: Path::new("/cache/file.bin"),
            total: Some(10),
        };
        let stack = TransferProgressStack::begin(&observers, &desc);
        assert_eq!(stack.len(), 2);
        assert!(!stack.is_empty());
        assert_eq!(format!("{stack:?}"), "TransferProgressStack { handles: 2 }");

        stack.position(3);
        stack.position(10);
        stack.finish(TransferOutcome::Complete);

        let expected = vec![
            CacheProgressEvent::Begin {
                source: "https://example.invalid/file.bin".to_string(),
                dest: Path::new("/cache/file.bin").to_path_buf(),
                total: Some(10),
            },
            CacheProgressEvent::Position(3),
            CacheProgressEvent::Position(10),
            CacheProgressEvent::Finish(Ok(())),
        ];
        assert_eq!(a.events(), expected);
        assert_eq!(b.events(), expected);
    }

    /// Observers are reached in registration order, on `begin` and on each
    /// event after it.
    #[test]
    fn test_stack_keeps_registration_order() {
        /// Writes its tag into a shared log on every call.
        #[derive(Debug)]
        struct Tagged {
            tag: &'static str,
            log: Arc<Mutex<Vec<String>>>,
        }
        struct TaggedHandle {
            tag: &'static str,
            log: Arc<Mutex<Vec<String>>>,
        }
        impl TransferObserver for Tagged {
            fn begin(
                &self,
                _: &TransferDesc<'_>,
            ) -> Box<dyn TransferProgress> {
                self.log.lock().unwrap().push(format!("{}:begin", self.tag));
                Box::new(TaggedHandle {
                    tag: self.tag,
                    log: self.log.clone(),
                })
            }
        }
        impl TransferProgress for TaggedHandle {
            fn position(
                &self,
                bytes: u64,
            ) {
                self.log
                    .lock()
                    .unwrap()
                    .push(format!("{}:position {bytes}", self.tag));
            }

            fn finish(
                &self,
                outcome: TransferOutcome<'_>,
            ) {
                self.log
                    .lock()
                    .unwrap()
                    .push(format!("{}:finish {outcome:?}", self.tag));
            }
        }

        let log = Arc::new(Mutex::new(Vec::new()));
        let observers: Vec<Arc<dyn TransferObserver>> = vec![
            Arc::new(Tagged {
                tag: "first",
                log: log.clone(),
            }),
            Arc::new(Tagged {
                tag: "second",
                log: log.clone(),
            }),
        ];

        let desc = TransferDesc {
            source: "src",
            dest: Path::new("dest"),
            total: None,
        };
        let stack = TransferProgressStack::begin(&observers, &desc);
        stack.position(1);
        stack.finish(TransferOutcome::Failed("boom"));

        assert_eq!(
            *log.lock().unwrap(),
            vec![
                "first:begin",
                "second:begin",
                "first:position 1",
                "second:position 1",
                "first:finish Failed(\"boom\")",
                "second:finish Failed(\"boom\")",
            ]
        );
    }

    /// No observers: the stack is empty and every call is a no-op.
    #[test]
    fn test_empty_stack_is_inert() {
        let desc = TransferDesc {
            source: "src",
            dest: Path::new("dest"),
            total: None,
        };
        let stack = TransferProgressStack::begin(&[], &desc);
        assert!(stack.is_empty());
        assert_eq!(stack.len(), 0);
        stack.position(5);
        stack.finish(TransferOutcome::Complete);
    }
}
