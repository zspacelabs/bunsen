//! What a resource cache holds, and removing it.
use alloc::fmt;
use core::str::FromStr;
use std::{
    fs,
    path::{
        Path,
        PathBuf,
    },
    time::SystemTime,
};

use crate::{
    data::resources::{
        RESOURCES_DIR,
        ResourceCache,
        cache::FETCHING_DIR,
    },
    errors::{
        BunsenError,
        BunsenResult,
        sys_at,
    },
};

/// A file in a [`ResourceCache`]:
/// `<cache>/resources/<name>/<pin>/<file>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedFile {
    /// The name it is cached under: a catalog resource's full name
    /// (`openai/whisper/base/checkpoint`), an `hf:` repo's
    /// (`hf/openai/whisper-tiny/checkpoint`), or `given` for a path's.
    pub name: String,

    /// The directory pinning it: its SHA-256, or `.fetching` for an
    /// unpinned download not yet hashed.
    pub pin: String,

    /// Its path under the pin, without the `.partial` of an unfinished
    /// download: a file name, or a relative path (`encoder/config.json`).
    pub file: String,

    /// Where it is.
    pub path: PathBuf,

    /// Its size.
    pub bytes: u64,

    /// An unfinished download (`<file>.partial`), which a fetch resumes.
    pub partial: bool,

    /// When it came into the cache (its creation time), where the file
    /// system records it.
    pub created: Option<SystemTime>,

    /// When it was last loaded (its modification time): a load that finds
    /// it in the cache sets it ([`ResourceCache`]'s "Use"), and a download
    /// is its first use.
    pub last_used: Option<SystemTime>,
}

/// Which of a [`ResourceCache`]'s files: every one, or those whose name is
/// under a name.
///
/// Parsed from `""` (every file) or a `/`-separated name: `qwen` selects
/// every Qwen resource, `openai/whisper/base` one build's, `hf` every file
/// fetched from the Hub off the catalog.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CacheSelector {
    /// The name the files' names are under, or every file.
    pub prefix: Option<String>,
}

impl CacheSelector {
    /// Whether a file cached under `name` is selected: the name is the
    /// prefix, or under it.
    pub fn matches(
        &self,
        name: &str,
    ) -> bool {
        self.prefix.as_deref().is_none_or(|p| {
            name == p
                || name
                    .strip_prefix(p)
                    .is_some_and(|rest| rest.starts_with('/'))
        })
    }
}

impl FromStr for CacheSelector {
    type Err = BunsenError;

    /// # Errors
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal) for an empty
    /// segment.
    fn from_str(s: &str) -> BunsenResult<Self> {
        if s.is_empty() {
            return Ok(Self::default());
        }
        if s.split('/').any(str::is_empty) {
            return Err(BunsenError::illegal(format!(
                "cache selector {s:?}: expected a `/`-separated name, with no empty segment"
            )));
        }
        Ok(Self {
            prefix: Some(s.to_string()),
        })
    }
}

impl fmt::Display for CacheSelector {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        match &self.prefix {
            None => write!(f, "every resource"),
            Some(prefix) => write!(f, "{prefix}"),
        }
    }
}

/// Whether `segment` is a SHA-256 pin: 64 lowercase hex digits.
pub(super) fn is_sha256(segment: &str) -> bool {
    segment.len() == 64
        && segment
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The files under `dir`, at any depth, in path order; none when `dir` does
/// not exist.
pub(super) fn files_under(dir: &Path) -> BunsenResult<Vec<(PathBuf, fs::Metadata)>> {
    let mut out = Vec::new();
    if !dir.is_dir() {
        return Ok(out);
    }
    let mut stack = vec![dir.to_path_buf()];
    while let Some(at) = stack.pop() {
        for entry in fs::read_dir(&at).map_err(sys_at("read the directory", &at))? {
            let entry = entry.map_err(sys_at("read the directory", &at))?;
            let path = entry.path();
            let meta = entry
                .metadata()
                .map_err(sys_at("read the metadata of", &path))?;
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                out.push((path, meta));
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

impl ResourceCache {
    /// The directory holding every cached file: `<cache>/resources`.
    pub fn resources_dir(&self) -> PathBuf {
        self.cache_dir().join(RESOURCES_DIR)
    }

    /// The files the cache holds under `selector`, in path order.
    ///
    /// A file's pin is the first segment of its path that is a SHA-256, or
    /// `.fetching` for an unpinned download not yet filed under its digest;
    /// the name is what precedes it, and the file what follows. Anything
    /// else under the resources directory is not the cache's, and is not
    /// listed.
    ///
    /// # Errors
    /// A [`Sys`](crate::errors::BunsenErrorKind::Sys) error if a directory or
    /// a file's metadata cannot be read.
    pub fn cached_files(
        &self,
        selector: &CacheSelector,
    ) -> BunsenResult<Vec<CachedFile>> {
        let root = self.resources_dir();
        let mut out = Vec::new();
        for (path, meta) in files_under(&root)? {
            let Ok(relative) = path.strip_prefix(&root) else {
                continue;
            };
            let Some(segments) = relative
                .components()
                .map(|c| c.as_os_str().to_str().map(str::to_string))
                .collect::<Option<Vec<String>>>()
            else {
                continue;
            };
            let at = match segments
                .iter()
                .position(|s| is_sha256(s) || s == FETCHING_DIR)
            {
                Some(at) if at > 0 => at,
                _ => continue,
            };
            if at + 1 >= segments.len() {
                continue;
            }
            let entry = segments[..at].join("/");
            if !selector.matches(&entry) {
                continue;
            }
            let name = segments[at + 1..].join("/");
            let (file, partial) = match name.strip_suffix(".partial") {
                Some(file) => (file.to_string(), true),
                None => (name, false),
            };
            out.push(CachedFile {
                name: entry,
                pin: segments[at].clone(),
                file,
                path,
                bytes: meta.len(),
                partial,
                created: meta.created().ok(),
                last_used: meta.modified().ok(),
            });
        }
        Ok(out)
    }

    /// Removes `files` from the cache, and the directories they leave empty
    /// under its resources directory.
    ///
    /// # Returns
    /// The bytes freed.
    ///
    /// # Errors
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal), removing
    /// nothing, if a file is not under the cache's resources directory; a
    /// [`Sys`](crate::errors::BunsenErrorKind::Sys) error if one cannot be
    /// removed, after those before it were.
    pub fn remove_cached(
        &self,
        files: &[CachedFile],
    ) -> BunsenResult<u64> {
        let paths: Vec<&Path> = files.iter().map(|f| f.path.as_path()).collect();
        self.remove_cached_paths(&paths)
    }

    /// [`remove_cached`](Self::remove_cached) by path: removes the files at
    /// `paths` and the directories they leave empty under the resources
    /// directory.
    ///
    /// # Returns
    /// The bytes freed.
    ///
    /// # Errors
    /// As [`remove_cached`](Self::remove_cached).
    pub fn remove_cached_paths(
        &self,
        paths: &[&Path],
    ) -> BunsenResult<u64> {
        let root = self.resources_dir();
        if let Some(stray) = paths.iter().find(|p| !p.starts_with(&root)) {
            return Err(BunsenError::illegal(format!(
                "{} is not in the resource cache at {}",
                stray.display(),
                root.display()
            )));
        }
        let mut freed = 0;
        for path in paths {
            let bytes = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            fs::remove_file(path).map_err(sys_at("remove", path))?;
            freed += bytes;
            // The directories above it, up to the resources directory, while
            // each is empty.
            let mut dir = path.parent();
            while let Some(d) = dir.filter(|d| *d != root && d.starts_with(&root)) {
                if fs::remove_dir(d).is_err() {
                    break;
                }
                dir = d.parent();
            }
        }
        Ok(freed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::{
            cache::BunsenDiskCacheOptions,
            resources::ResourceCacheOptions,
        },
        errors::testing::ErrorMatcher,
    };

    fn cache_in(dir: &Path) -> ResourceCache {
        ResourceCache::new(
            ResourceCacheOptions::default()
                .with_disk(
                    BunsenDiskCacheOptions::default()
                        .with_cache_dir(Some(dir.join("cache")))
                        .without_transfer_observers(),
                )
                .with_offline(true),
        )
        .unwrap()
    }

    fn put(
        cache: &ResourceCache,
        rel: &str,
        bytes: usize,
    ) {
        let path = cache.resources_dir().join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, vec![0u8; bytes]).unwrap();
    }

    /// An empty selector matches everything; a selector matches its own name
    /// and the names below it, whole segments only, and prints as parsed; an
    /// empty segment is refused as `Illegal`.
    #[test]
    fn test_selector() {
        assert_eq!(
            "".parse::<CacheSelector>().unwrap(),
            CacheSelector::default()
        );
        let qwen: CacheSelector = "qwen".parse().unwrap();
        assert_eq!(qwen.prefix.as_deref(), Some("qwen"));
        assert!(qwen.matches("qwen") && qwen.matches("qwen/qwen3/qwen3-0.6b/checkpoint"));
        assert!(!qwen.matches("qwen3") && !qwen.matches("openai/whisper/base/checkpoint"));
        let build: CacheSelector = "openai/whisper/base".parse().unwrap();
        assert!(build.matches("openai/whisper/base/checkpoint"));
        assert!(!build.matches("openai/whisper/base.en/checkpoint"));
        assert_eq!(build.to_string(), "openai/whisper/base");
        for bad in ["/b", "a/", "a//b"] {
            ErrorMatcher::illegal()
                .message_contains(&format!("cache selector {bad:?}"))
                .message_contains("with no empty segment")
                .assert_err(&bad.parse::<CacheSelector>());
        }
    }

    /// Fills `cache` with four pinned files (one an unfinished download), a
    /// stray file with no pin, and an unpinned download not yet filed;
    /// returns the pins of the four, in the order put.
    fn populate(cache: &ResourceCache) -> [String; 4] {
        let a = "a".repeat(64);
        let b = "b".repeat(64);
        let c = "c".repeat(64);
        let d = "d".repeat(64);
        put(
            cache,
            &format!("openai/whisper/tiny/checkpoint/{a}/tiny.pt"),
            3,
        );
        put(
            cache,
            &format!("openai/whisper/base/checkpoint/{b}/base.pt.partial"),
            5,
        );
        put(cache, &format!("hf/o/r/config/{c}/config.json"), 7);
        put(
            cache,
            &format!("laya/laya/laya/encoder_config/{d}/encoder/config.json"),
            11,
        );
        // No pin in its path: not the cache's.
        put(cache, "openai/stray.txt", 1);
        // An unpinned download, not yet hashed.
        put(
            cache,
            "hf/01-ai/yi/listing/.fetching/01-ai--yi--main.json.partial",
            13,
        );
        [a, b, c, d]
    }

    /// Files are listed in path order, each by its name and pin (a SHA-256,
    /// or `.fetching` for an unpinned download not yet filed), with an
    /// unfinished download marked and a relative path kept whole; a file
    /// with no pin in its path is not listed.
    #[test]
    fn test_list() {
        let dir = tempfile::tempdir().unwrap();
        let cache = cache_in(dir.path());
        assert!(
            cache
                .cached_files(&CacheSelector::default())
                .unwrap()
                .is_empty()
        );

        let [a, _b, c, _d] = populate(&cache);

        let all = cache.cached_files(&CacheSelector::default()).unwrap();
        let names: Vec<(&str, &str, bool)> = all
            .iter()
            .map(|f| (f.name.as_str(), f.file.as_str(), f.partial))
            .collect();
        assert_eq!(
            names,
            [
                ("hf/01-ai/yi/listing", "01-ai--yi--main.json", true),
                ("hf/o/r/config", "config.json", false),
                (
                    "laya/laya/laya/encoder_config",
                    "encoder/config.json",
                    false
                ),
                ("openai/whisper/base/checkpoint", "base.pt", true),
                ("openai/whisper/tiny/checkpoint", "tiny.pt", false),
            ]
        );
        assert_eq!(all[0].pin, FETCHING_DIR);
        assert_eq!(all[1].pin, c);
        assert_eq!(all[3].bytes, 5);
        assert_eq!(all[4].pin, a);
    }

    /// Files selected by a name prefix are removed, freeing their bytes and
    /// the directories they leave empty; a directory still holding another
    /// file stays.
    #[test]
    fn test_remove() {
        let dir = tempfile::tempdir().unwrap();
        let cache = cache_in(dir.path());
        populate(&cache);

        let whisper = cache
            .cached_files(&"openai/whisper".parse().unwrap())
            .unwrap();
        assert_eq!(whisper.len(), 2);
        assert_eq!(cache.remove_cached(&whisper).unwrap(), 8);
        assert!(!cache.resources_dir().join("openai/whisper").exists());
        // The stray file keeps `openai` itself.
        assert!(cache.resources_dir().join("openai/stray.txt").exists());
        assert!(cache.resources_dir().join("hf/o/r/config").exists());

        let hf = cache.cached_files(&"hf".parse().unwrap()).unwrap();
        assert_eq!(cache.remove_cached(&hf).unwrap(), 20);
        assert!(!cache.resources_dir().join("hf").exists());
        assert_eq!(
            cache.cached_files(&CacheSelector::default()).unwrap().len(),
            1
        );
    }

    /// Removing a file whose path is outside the resource cache is refused
    /// as `Illegal`.
    #[test]
    fn test_remove_refuses_a_file_outside_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = cache_in(dir.path());
        populate(&cache);
        let all = cache.cached_files(&CacheSelector::default()).unwrap();

        let mut outside = all[1].clone();
        outside.path = dir.path().join("elsewhere");
        ErrorMatcher::illegal()
            .message_contains("is not in the resource cache at")
            .assert_err(&cache.remove_cached(&[outside]));
    }
}
