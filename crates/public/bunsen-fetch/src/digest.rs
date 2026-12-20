//! Digests: SHA-256 over files and streams.
use std::{
    fs,
    io::{
        self,
        Read,
    },
    path::Path,
};

use bunsen_errors::{
    BunsenResult,
    sys_at,
};
use sha2::{
    Digest,
    Sha256,
};

/// A reader that digests what passes through it, so a transfer is hashed as
/// it lands rather than read back afterwards.
pub struct HashingReader<R> {
    inner: R,
    hasher: Sha256,
}

impl<R> HashingReader<R> {
    /// Wraps `inner`.
    pub fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
        }
    }

    /// The lowercase hex SHA-256 of everything read so far.
    pub fn hex_digest(&self) -> String {
        self.hasher
            .clone()
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }
}

impl<R: Read> Read for HashingReader<R> {
    fn read(
        &mut self,
        buf: &mut [u8],
    ) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }
}

/// The lowercase hex SHA-256 of everything `reader` yields.
///
/// # Errors
/// As `reader`'s reads: the `io::Error` is the reader's to sort, since only
/// its caller knows what the reader reads from.
pub fn sha256_of_reader(reader: impl Read) -> io::Result<String> {
    let mut reader = HashingReader::new(reader);
    io::copy(&mut reader, &mut io::sink())?;
    Ok(reader.hex_digest())
}

/// The lowercase hex SHA-256 of `bytes`.
pub fn sha256_of_bytes(bytes: &[u8]) -> String {
    let mut reader = HashingReader::new(bytes);
    io::copy(&mut reader, &mut io::sink()).expect("reading a slice");
    reader.hex_digest()
}

/// The lowercase hex SHA-256 of a file, read in chunks so a multi-gigabyte
/// file stays off the heap.
///
/// # Errors
/// If the file cannot be read, sorted by its `io::Error` and naming the path
/// (see [`sys_at`]): [`Absent`](bunsen_errors::BunsenErrorCategory::Absent)
/// for a missing or forbidden file, usually
/// [`Sys`](bunsen_errors::BunsenErrorCategory::Sys) otherwise.
pub fn sha256_of(path: &Path) -> BunsenResult<String> {
    let file = fs::File::open(path).map_err(sys_at("open", path))?;
    sha256_of_reader(file).map_err(sys_at("read", path))
}

#[cfg(test)]
mod tests {
    use bunsen_errors::testing::ErrorMatcher;

    use super::*;

    /// `abc`'s digest, through a file and through the reader.
    #[test]
    fn test_digests() {
        const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert_eq!(sha256_of_reader(&b"abc"[..]).unwrap(), ABC);
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.txt");
        fs::write(&file, b"abc").unwrap();
        assert_eq!(sha256_of(&file).unwrap(), ABC);
        let missing = dir.path().join("missing");
        ErrorMatcher::absent()
            .message_eq(&format!("{}: not found", missing.display()))
            .assert_err(&sha256_of(&missing));
    }

    /// A slice's digest is a reader's.
    #[test]
    fn test_sha256_of_bytes() {
        assert_eq!(
            sha256_of_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
