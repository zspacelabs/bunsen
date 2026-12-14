//! Safetensors checkpoints: one file, or the shards of one.

use alloc::collections::{
    BTreeMap,
    BTreeSet,
};
use core::fmt::Display;
use std::{
    io::Read,
    path::{
        Path,
        PathBuf,
    },
};

use burn::store::{
    ModuleSnapshot,
    SafetensorsStore,
    SafetensorsStoreError,
};
use serde::Deserialize;

#[cfg(feature = "cache")]
use crate::data::resources::{
    Resource,
    ResourceCache,
    ResourceSet,
};
use crate::{
    data::resources::LoadedResourceSet,
    errors::{
        BunsenError,
        BunsenErrorKind,
        BunsenResult,
        ParseError,
        sys_at,
    },
};

/// The longest header accepted, `safetensors`' own bound: 100 MB.
const MAX_HEADER_LEN: u64 = 100_000_000;

/// One tensor as a safetensors header describes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetensorsEntry {
    /// The element type, as the file spells it: `F16`, `F32`, `BF16`.
    pub dtype: String,

    /// The shape.
    pub shape: Vec<usize>,
}

/// The header of a safetensors file: every tensor's name, element type
/// and shape, read without touching the data.
///
/// This is how a kit learns a checkpoint's geometry before loading it;
/// [`SafetensorsCheckpoint::headers`] merges it across shards.
///
/// # Errors
/// An `io::Error` sorted by [`sys_at`], naming the path, for a file that
/// cannot be read: a [`Lookup`](BunsenErrorKind::Lookup) for one that is not
/// there. [`InvalidResource`](BunsenErrorKind::InvalidResource), with a
/// [`ParseError`], for a file that is not safetensors: one shorter than the
/// length prefix, a header that is not JSON or whose entries lack a dtype
/// or a shape; a header length past the file or past 100 MB is refused
/// before anything is allocated for it.
pub fn read_safetensors_header(path: &Path) -> BunsenResult<BTreeMap<String, SafetensorsEntry>> {
    let mut file = std::fs::File::open(path).map_err(sys_at("open", path))?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            not_safetensors(
                path,
                "safetensors file",
                "shorter than its 8-byte length prefix",
            )
        } else {
            sys_at("read", path)(e)
        }
    })?;
    let len = u64::from_le_bytes(len);
    let file_len = file.metadata().map_err(sys_at("stat", path))?.len();
    if len > MAX_HEADER_LEN || len.saturating_add(8) > file_len {
        return Err(not_safetensors(
            path,
            "safetensors file",
            format!("a header of {len} bytes, in a file of {file_len}"),
        ));
    }
    let len = usize::try_from(len).map_err(|e| {
        BunsenError::internal(format!(
            "a header of {len} bytes, checked, does not fit usize"
        ))
        .with_cause(e)
    })?;
    let mut header = vec![0u8; len];
    file.read_exact(&mut header).map_err(sys_at("read", path))?;
    header_entries(path, &header)
}

/// The entries of a safetensors header, `header` (the JSON after the
/// length prefix), of the file `path` names.
///
/// # Errors
/// [`InvalidResource`](BunsenErrorKind::InvalidResource), with a
/// [`ParseError`], as [`read_safetensors_header`].
fn header_entries(
    path: &Path,
    header: &[u8],
) -> BunsenResult<BTreeMap<String, SafetensorsEntry>> {
    let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(header)
        .map_err(|e| {
            BunsenError::from_cause(
                BunsenErrorKind::InvalidResource,
                ParseError::new("safetensors header")
                    .at(path.display())
                    .with_source(e),
            )
        })?;

    let mut entries = BTreeMap::new();
    for (name, value) in header {
        if name == "__metadata__" {
            continue;
        }
        let dtype = value
            .get("dtype")
            .and_then(|d| d.as_str())
            .ok_or_else(|| {
                not_safetensors(path, "safetensors header", format!("{name}: no dtype"))
            })?
            .to_string();
        let shape = value
            .get("shape")
            .and_then(|s| s.as_array())
            .ok_or_else(|| {
                not_safetensors(path, "safetensors header", format!("{name}: no shape"))
            })?
            .iter()
            .map(|d| {
                d.as_u64()
                    .and_then(|d| usize::try_from(d).ok())
                    .ok_or_else(|| {
                        not_safetensors(
                            path,
                            "safetensors header",
                            format!("{name}: a shape that is not usize"),
                        )
                    })
            })
            .collect::<BunsenResult<Vec<usize>>>()?;
        entries.insert(name, SafetensorsEntry { dtype, shape });
    }
    Ok(entries)
}

/// The header of the safetensors resource `res`, read through `cache`, as
/// [`read_safetensors_header`] reads a file's, without bringing the file
/// local: its length prefix, then the header,
/// each a [`read_prefix`](ResourceCache::read_prefix) (for a remote file, a
/// range request of a few bytes, then of the header's).
///
/// # Errors
/// As [`read_prefix`](ResourceCache::read_prefix);
/// [`InvalidResource`](BunsenErrorKind::InvalidResource), with a
/// [`ParseError`], as [`read_safetensors_header`] refuses a file, under the
/// resource's name.
#[cfg(feature = "cache")]
pub fn read_safetensors_header_in(
    cache: &ResourceCache,
    res: &Resource,
) -> BunsenResult<BTreeMap<String, SafetensorsEntry>> {
    let origin = PathBuf::from(&res.name);
    let prefix = cache.read_prefix(res, 8)?;
    let Ok(len) = <[u8; 8]>::try_from(prefix.as_slice()) else {
        return Err(not_safetensors(
            &origin,
            "safetensors file",
            "shorter than its 8-byte length prefix",
        ));
    };
    let len = u64::from_le_bytes(len);
    if len > MAX_HEADER_LEN {
        return Err(not_safetensors(
            &origin,
            "safetensors file",
            format!("a header of {len} bytes"),
        ));
    }
    let bytes = cache.read_prefix(res, 8 + len)?;
    if (bytes.len() as u64) < 8 + len {
        return Err(not_safetensors(
            &origin,
            "safetensors file",
            format!("a header of {len} bytes, in a file of {}", bytes.len()),
        ));
    }
    header_entries(&origin, &bytes[8..])
}

/// The headers of the checkpoint under `key` in `map`, merged, its files
/// not brought local ([`read_safetensors_header_in`]): the one file keyed
/// `key`, or the shards keyed `key.<n>` (the index, `key.index`, aside).
/// What a header check reads of a checkpoint too large to fetch.
///
/// # Errors
/// As [`read_safetensors_header_in`]; [`ResourceSet::try_get`] when `map` has
/// nothing under `key`; [`InvalidResource`](BunsenErrorKind::InvalidResource)
/// for a tensor two shards both hold.
#[cfg(feature = "cache")]
pub fn read_checkpoint_headers(
    cache: &ResourceCache,
    map: &ResourceSet,
    key: &str,
) -> BunsenResult<BTreeMap<String, SafetensorsEntry>> {
    if let Some(single) = map.get(key) {
        return read_safetensors_header_in(cache, single);
    }
    let index = format!("{key}.index");
    let shards: Vec<&Resource> = map
        .family(key)
        .resources
        .into_iter()
        .filter(|(k, _)| *k != index)
        .map(|(k, _)| map.get(&k).expect("a key of the family"))
        .collect();
    if shards.is_empty() {
        map.try_get(key)?;
    }
    merge_shard_headers(
        shards
            .into_iter()
            .map(|shard| Ok((&shard.name, read_safetensors_header_in(cache, shard)?))),
    )
}

/// The headers of a checkpoint's shards, merged: each shard read in turn,
/// as `(name, header)`, its name the context of a collision.
///
/// # Errors
/// The first shard's that fails to read;
/// [`InvalidResource`](BunsenErrorKind::InvalidResource) for a tensor two
/// shards both hold.
fn merge_shard_headers<N: Display>(
    shards: impl IntoIterator<Item = BunsenResult<(N, BTreeMap<String, SafetensorsEntry>)>>
) -> BunsenResult<BTreeMap<String, SafetensorsEntry>> {
    let mut merged = BTreeMap::new();
    for shard in shards {
        let (shard, header) = shard?;
        for (name, entry) in header {
            if merged.insert(name.clone(), entry).is_some() {
                return Err(BunsenError::invalid_resource(format!(
                    "{name} is in more than one shard"
                ))
                .context(shard));
            }
        }
    }
    Ok(merged)
}

/// An [`InvalidResource`](BunsenErrorKind::InvalidResource) error: the file
/// at `path` does not parse as `what`, for `reason`.
#[track_caller]
fn not_safetensors(
    path: &Path,
    what: &'static str,
    reason: impl Display,
) -> BunsenError {
    BunsenError::from_cause(
        BunsenErrorKind::InvalidResource,
        ParseError::new(what).at(path.display()).because(reason),
    )
}

/// `model.safetensors.index.json`: the shard each tensor is in.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
pub struct SafetensorsIndex {
    /// What the writer recorded: `total_size`, say.
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,

    /// Tensor name to shard file name.
    pub weight_map: BTreeMap<String, String>,
}

impl SafetensorsIndex {
    /// Reads an index file.
    ///
    /// # Errors
    /// An `io::Error` sorted by [`sys_at`], naming the path, for a file that
    /// cannot be opened;
    /// [`InvalidResource`](BunsenErrorKind::InvalidResource), with a
    /// [`ParseError`], for one that is not an index.
    pub fn read(path: &Path) -> BunsenResult<Self> {
        let file = std::fs::File::open(path).map_err(sys_at("open", path))?;
        serde_json::from_reader(std::io::BufReader::new(file)).map_err(|e| {
            BunsenError::from_cause(
                BunsenErrorKind::InvalidResource,
                ParseError::new("safetensors index")
                    .at(path.display())
                    .with_source(e),
            )
        })
    }

    /// The shard files the index names, each once, in name order.
    pub fn shards(&self) -> Vec<&str> {
        let set: BTreeSet<&str> = self.weight_map.values().map(String::as_str).collect();
        set.into_iter().collect()
    }
}

/// A checkpoint in safetensors: one file, or the shards of one.
///
/// `transformers` saves a model as `model.safetensors` until it passes a
/// shard-size limit, then as `model-00001-of-0000N.safetensors` and so on,
/// with `model.safetensors.index.json`, whose `weight_map`
/// ([`SafetensorsIndex`]) names the shard each tensor is in. A
/// `SafetensorsCheckpoint` is either: [`from_loaded`](Self::from_loaded)
/// gathers it from a
/// [family](crate::data::resources::LoadedResourceSet::family) of resources
/// under the kit's checkpoint key, the one file or the index and the shards it
/// names. That is the layout `transformers` saves a model in.
///
/// A kit's [`ConstructInit`](crate::data::builds::ConstructInit)
/// hook makes one from the [`LoadedResourceSet`] the cache brought local.
/// [`headers`](Self::headers) reads every tensor's name, element type and shape
/// without touching the data. [`load_into`](Self::load_into) loads every shard
/// into a module through `burn-store`'s [`SafetensorsStore`], configured by the
/// kit (its name remaps, its adapter), and checks that every parameter of the
/// module was found in some shard. A safetensors file is contiguous and
/// row-major, so the `PyTorch` adapter's `Linear` transposition is right
/// as it stands; the strided-view repair `OpenAI`'s `.pt` files need does
/// not apply. Whisper's hook reads a `transformers` checkpoint this way.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetensorsCheckpoint {
    /// The files, in shard order; one for a checkpoint that is one file.
    pub shards: Vec<PathBuf>,
}

/// What a load found: the tensors applied, and the file tensors no
/// parameter took.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SafetensorsApplied {
    /// The parameters applied, by the module's names, in name order.
    pub applied: Vec<String>,

    /// The tensors of the files no parameter took, by their file names.
    pub unused: Vec<String>,
}

impl SafetensorsCheckpoint {
    /// A checkpoint that is one file.
    pub fn single(path: impl Into<PathBuf>) -> Self {
        Self {
            shards: vec![path.into()],
        }
    }

    /// The checkpoint under `key` in `loaded`: the one file keyed `key`,
    /// or the index keyed `key.index` and the shards keyed `key.<n>`,
    /// which must be exactly the files the index names.
    ///
    /// # Errors
    /// As [`LoadedResourceSet::expect`] when `loaded` has nothing under `key`,
    /// naming what it has; as [`SafetensorsIndex::read`] for the index.
    /// [`InvalidResource`](BunsenErrorKind::InvalidResource), under a frame
    /// naming the resource set, for a family with no index, or shards that
    /// are not the index's.
    pub fn from_loaded(
        loaded: &LoadedResourceSet,
        key: &str,
    ) -> BunsenResult<Self> {
        if let Some(single) = loaded.get(key) {
            return Ok(Self::single(&single.path));
        }
        let family = loaded.family(key);
        if family.is_empty() {
            loaded.expect(key)?;
        }
        let index_key = format!("{key}.index");
        let Some((_, index)) = family.iter().find(|(k, _)| *k == index_key) else {
            return Err(BunsenError::invalid_resource(format!(
                "{} shards under {key:?} and no {index_key:?}",
                family.len()
            ))
            .context(&loaded.map.name));
        };
        let index = SafetensorsIndex::read(&index.path)?;
        let named: Vec<&str> = index.shards();
        let mut by_file: BTreeMap<&str, &Path> = BTreeMap::new();
        for (k, part) in &family {
            if *k == index_key {
                continue;
            }
            let file = part
                .path
                .file_name()
                .and_then(|f| f.to_str())
                .unwrap_or_default();
            by_file.insert(file, &part.path);
        }
        let have: Vec<&str> = by_file.keys().copied().collect();
        if have != named {
            let list = |files: &[&str]| {
                if files.is_empty() {
                    "none".to_string()
                } else {
                    files.join("\n  ")
                }
            };
            return Err(BunsenError::invalid_resource(
                "the map's shards are not the ones the index names",
            )
            .with_details(format!(
                "the index names:\n  {}\nthe map has:\n  {}",
                list(&named),
                list(&have)
            ))
            .context(&loaded.map.name));
        }
        Ok(Self {
            shards: named.iter().map(|f| by_file[f].to_path_buf()).collect(),
        })
    }

    /// The headers of every shard, merged: every tensor's name, element
    /// type and shape.
    ///
    /// # Errors
    /// As [`read_safetensors_header`];
    /// [`InvalidResource`](BunsenErrorKind::InvalidResource) for a tensor two
    /// shards both hold.
    pub fn headers(&self) -> BunsenResult<BTreeMap<String, SafetensorsEntry>> {
        merge_shard_headers(
            self.shards
                .iter()
                .map(|shard| Ok((shard.display(), read_safetensors_header(shard)?))),
        )
    }

    /// Every tensor of every shard, in shard order: for a kit that applies
    /// them itself, through
    /// [`apply_named_tensors`](super::apply_named_tensors), say.
    ///
    /// # Errors
    /// [`Sys`](BunsenErrorKind::Sys) when a shard cannot be read;
    /// [`InvalidResource`](BunsenErrorKind::InvalidResource), with the
    /// store's error, for a shard the store refuses.
    pub fn tensors(&self) -> BunsenResult<Vec<burn::store::burn_pack::Tensor>> {
        use burn::store::ModuleStore;

        let mut out = Vec::new();
        for shard in &self.shards {
            let tensors = SafetensorsStore::from_file(shard.clone())
                .get_all_tensors()
                .map_err(|e| store_error(shard, e))?
                .values()
                .cloned()
                .collect::<Vec<_>>();
            out.extend(tensors);
        }
        Ok(out)
    }

    /// Loads every shard into `module`, each through a store `configure`
    /// sets up from the bare one (the kit's name remaps and adapter), and
    /// checks that every parameter of the module was found in some shard.
    ///
    /// # Errors
    /// Under a frame naming the shard, the store's error as the cause: an
    /// `io::Error` sorted by [`sys_at`] for a file that cannot be read;
    /// [`InvalidResource`](BunsenErrorKind::InvalidResource), with the
    /// [`SafetensorsStoreError`], for anything else the store refuses, a
    /// tensor whose shape does not fit its parameter say.
    /// [`InvalidResource`](BunsenErrorKind::InvalidResource) naming the
    /// parameters no shard held, listed in the details.
    pub fn load_into<M: ModuleSnapshot>(
        &self,
        module: &mut M,
        configure: impl Fn(SafetensorsStore) -> SafetensorsStore,
    ) -> BunsenResult<SafetensorsApplied> {
        let mut applied = BTreeSet::new();
        let mut unused = BTreeSet::new();
        let mut all: Option<BTreeSet<String>> = None;
        for shard in &self.shards {
            let mut store =
                configure(SafetensorsStore::from_file(shard.clone()).allow_partial(true));
            let result = module
                .load_from(&mut store)
                .map_err(|e| store_error(shard, e))?;
            if all.is_none() {
                let mut every: BTreeSet<String> = result.applied.iter().cloned().collect();
                every.extend(result.missing.iter().map(|(path, _)| path.clone()));
                every.extend(result.skipped.iter().cloned());
                all = Some(every);
            }
            applied.extend(result.applied.iter().cloned());
            unused.extend(result.unused.iter().cloned());
        }
        let never: Vec<String> = all
            .unwrap_or_default()
            .into_iter()
            .filter(|p| !applied.contains(p))
            .collect();
        if !never.is_empty() {
            let mut error = BunsenError::invalid_resource(format!(
                "the checkpoint lacks {} of the model's parameters: {}{}",
                never.len(),
                never
                    .iter()
                    .take(8)
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                if never.len() > 8 { ", ..." } else { "" }
            ))
            .with_details(never.join("\n"));
            if let Some(first) = self.shards.first() {
                error = error.context(first.display());
            }
            return Err(error);
        }
        Ok(SafetensorsApplied {
            applied: applied.into_iter().collect(),
            unused: unused.into_iter().collect(),
        })
    }
}

/// The store's error for `shard`, sorted: an `io::Error` by [`sys_at`];
/// the rest, a format the store refuses or a tensor that does not fit,
/// [`InvalidResource`](BunsenErrorKind::InvalidResource) with the store's
/// error as the cause.
#[track_caller]
fn store_error(
    shard: &Path,
    error: SafetensorsStoreError,
) -> BunsenError {
    match error {
        SafetensorsStoreError::Io(e) => sys_at("load", shard)(e),
        other => BunsenError::invalid_resource("the store refused the shard")
            .with_cause(other)
            .context(shard.display()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::resources::{
            Provenance,
            ResolvedResource,
            ResourceSet,
        },
        errors::{
            LookupError,
            testing::ErrorMatcher,
        },
    };

    /// Writes a safetensors file with `header` and `data`.
    fn write_safetensors(
        path: &Path,
        header: &str,
        data: &[u8],
    ) {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        std::fs::write(path, bytes).unwrap();
    }

    /// A cache with its directory in `dir`.
    #[cfg(feature = "cache")]
    fn cache_in(dir: &Path) -> crate::data::resources::ResourceCache {
        use crate::data::{
            cache::BunsenDiskCacheOptions,
            resources::{
                ResourceCache,
                ResourceCacheOptions,
            },
        };
        ResourceCache::new(
            ResourceCacheOptions::default().with_disk(
                BunsenDiskCacheOptions::default()
                    .with_cache_dir(Some(dir.join("cache")))
                    .without_transfer_observers(),
            ),
        )
        .unwrap()
    }

    /// A checkpoint's headers through the cache, its files not brought
    /// local: the one file, or every shard's merged (the index aside); a
    /// tensor two shards hold, and a file shorter than its header says, are
    /// refused.
    #[test]
    #[cfg(feature = "cache")]
    fn test_checkpoint_headers_through_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = cache_in(dir.path());
        let shard = |name: &str, tensor: &str| {
            let path = dir.path().join(name);
            write_safetensors(
                &path,
                &format!(r#"{{"{tensor}":{{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}}}"#),
                &[0u8; 4],
            );
            path
        };
        let one = shard("one.safetensors", "a");
        let map = ResourceSet::new("m").with_resource(Resource::given("checkpoint", &one));
        let headers = read_checkpoint_headers(&cache, &map, "checkpoint").unwrap();
        assert_eq!(headers.keys().collect::<Vec<_>>(), ["a"]);
        assert_eq!(headers["a"].dtype, "BF16");

        let index = dir.path().join("index.json");
        std::fs::write(&index, "{}").unwrap();
        let sharded = |second: &str| {
            ResourceSet::new("m")
                .with_resource(Resource::given("checkpoint.index", &index))
                .with_resource(Resource::given("checkpoint.1", &one))
                .with_resource(Resource::given(
                    "checkpoint.2",
                    shard("two.safetensors", second),
                ))
        };
        let headers = read_checkpoint_headers(&cache, &sharded("b"), "checkpoint").unwrap();
        assert_eq!(headers.keys().collect::<Vec<_>>(), ["a", "b"]);
        ErrorMatcher::invalid_resource()
            .message_contains("a is in more than one shard")
            .assert_err(&read_checkpoint_headers(
                &cache,
                &sharded("a"),
                "checkpoint",
            ));
        ErrorMatcher::lookup().assert_err(&read_checkpoint_headers(&cache, &map, "weights"));

        let cut = dir.path().join("cut.safetensors");
        std::fs::write(&cut, b"\x40\x00\x00\x00\x00\x00\x00\x00{\"a\"").unwrap();
        ErrorMatcher::invalid_resource()
            .message_contains("a header of 64 bytes, in a file of 12")
            .assert_err(&read_safetensors_header_in(
                &cache,
                &Resource::given("checkpoint", &cut),
            ));
    }

    /// A remote file's header is two range requests, its length prefix and
    /// then the header; the file is not brought local.
    #[test]
    #[cfg(feature = "fetch")]
    fn test_a_remote_header_is_read_by_range() {
        use crate::data::{
            cache::testing::serve_ranges,
            resources::{
                CacheStatus,
                Source,
            },
        };
        let header = r#"{"w":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[0u8; 8]);
        let body: &'static [u8] = Box::leak(bytes.into_boxed_slice());
        let res = Resource {
            size: None,
            dtype: None,
            slot: "checkpoint".into(),
            file: "remote.safetensors".into(),
            sha256: None,
            format: Some(crate::data::resources::SAFETENSORS.into()),
            name: "test".into(),
            sources: vec![Source::Url(serve_ranges("remote.safetensors", body, 2))],
        };
        let dir = tempfile::tempdir().unwrap();
        let cache = cache_in(dir.path());
        let entries = read_safetensors_header_in(&cache, &res).unwrap();
        assert_eq!(entries["w"].shape, [1, 2]);
        assert_eq!(cache.status(&res), CacheStatus::Remote);
    }

    /// The header is read without the data; a file that is not
    /// safetensors is refused, not allocated for.
    #[test]
    fn test_the_header_is_read_alone() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("w.safetensors");
        write_safetensors(
            &path,
            r#"{"__metadata__":{"format":"pt"},"weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},"bias":{"dtype":"F16","shape":[2],"data_offsets":[24,28]}}"#,
            &[0u8; 28],
        );
        let header = read_safetensors_header(&path).unwrap();
        assert_eq!(header.keys().collect::<Vec<_>>(), ["bias", "weight"]);
        assert_eq!(
            header["weight"],
            SafetensorsEntry {
                dtype: "F32".to_string(),
                shape: vec![2, 3]
            }
        );
        assert_eq!(header["bias"].dtype, "F16");

        // "not a sa" as a little-endian length is enormous: refused, not
        // allocated for.
        let junk = dir.path().join("junk.safetensors");
        std::fs::write(&junk, b"not a safetensors file at all").unwrap();
        ErrorMatcher::invalid_resource()
            .message_contains("cannot parse safetensors file")
            .has_cause::<ParseError>()
            .assert_err(&read_safetensors_header(&junk));

        // Shorter than the length prefix: not safetensors either.
        let short = dir.path().join("short.safetensors");
        std::fs::write(&short, b"abc").unwrap();
        ErrorMatcher::invalid_resource()
            .message_contains("shorter than its 8-byte length prefix")
            .assert_err(&read_safetensors_header(&short));

        // Not there at all: a lookup of the path.
        ErrorMatcher::lookup()
            .has_cause::<LookupError>()
            .assert_err(&read_safetensors_header(
                &dir.path().join("absent.safetensors"),
            ));
    }

    /// A sharded checkpoint written to a temp dir, kept while the fixture
    /// lives: its index, which names `a` and `c` in shard 1 and `b` in shard
    /// 2, and the two shards.
    struct ShardedFixture {
        _dir: tempfile::TempDir,
        index_path: PathBuf,
        s1: PathBuf,
        s2: PathBuf,
    }

    fn sharded_fixture() -> ShardedFixture {
        let dir = tempfile::tempdir().unwrap();
        let index_path = dir.path().join("model.safetensors.index.json");
        std::fs::write(
            &index_path,
            r#"{"metadata":{"total_size":48},"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors","c":"model-00001-of-00002.safetensors"}}"#,
        )
        .unwrap();
        let shard = |name: &str, header: &str| {
            let path = dir.path().join(name);
            write_safetensors(&path, header, &[0u8; 24]);
            path
        };
        let s1 = shard(
            "model-00001-of-00002.safetensors",
            r#"{"a":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"#,
        );
        let s2 = shard(
            "model-00002-of-00002.safetensors",
            r#"{"b":{"dtype":"F32","shape":[6],"data_offsets":[0,24]}}"#,
        );
        ShardedFixture {
            _dir: dir,
            index_path,
            s1,
            s2,
        }
    }

    /// A loaded set named `sharded` holding `parts`, by key.
    fn loaded(parts: Vec<(&str, &Path)>) -> LoadedResourceSet {
        LoadedResourceSet {
            map: ResourceSet::new("sharded"),
            parts: parts
                .into_iter()
                .map(|(k, p)| {
                    (
                        k.to_string(),
                        ResolvedResource {
                            path: p.to_path_buf(),
                            provenance: Provenance::LocalDir,
                        },
                    )
                })
                .collect(),
        }
    }

    /// An index names its shards once each, in order, and keeps its
    /// metadata.
    #[test]
    fn test_an_index_names_its_shards_once_each() {
        let f = sharded_fixture();
        let index = SafetensorsIndex::read(&f.index_path).unwrap();
        assert_eq!(
            index.shards(),
            [
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors"
            ]
        );
        assert_eq!(index.metadata["total_size"], 48);
    }

    /// A checkpoint from loaded resources with an index is the index's
    /// shards, in its order, whatever the order of their keys; its headers
    /// are every shard's.
    #[test]
    fn test_a_sharded_checkpoint_follows_the_index() {
        let f = sharded_fixture();
        let sharded = loaded(vec![
            ("checkpoint.index", &f.index_path),
            ("checkpoint.00002", &f.s2),
            ("checkpoint.00001", &f.s1),
            ("config", &f.index_path),
        ]);
        let checkpoint = SafetensorsCheckpoint::from_loaded(&sharded, "checkpoint").unwrap();
        assert_eq!(checkpoint.shards, [f.s1.clone(), f.s2.clone()]);
        let headers = checkpoint.headers().unwrap();
        assert_eq!(headers.keys().collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!(headers["b"].shape, [6]);
    }

    /// Shard headers merge in order; a tensor two shards hold is refused
    /// under the second shard's name, and a shard that fails to read fails
    /// the merge with its own error.
    #[test]
    fn test_merge_shard_headers() {
        let entry = |dtype: &str| SafetensorsEntry {
            dtype: dtype.to_string(),
            shape: vec![2],
        };
        let header = |names: &[&str]| -> BTreeMap<String, SafetensorsEntry> {
            names
                .iter()
                .map(|n| (n.to_string(), entry("F32")))
                .collect()
        };
        let merged =
            merge_shard_headers([Ok(("s1", header(&["a"]))), Ok(("s2", header(&["b", "c"])))])
                .unwrap();
        assert_eq!(merged.keys().collect::<Vec<_>>(), ["a", "b", "c"]);
        ErrorMatcher::invalid_resource()
            .message_contains("b is in more than one shard")
            .frame_contains("s2")
            .assert_err(&merge_shard_headers([
                Ok(("s1", header(&["a", "b"]))),
                Ok(("s2", header(&["b"]))),
            ]));
        ErrorMatcher::kind(BunsenErrorKind::Sys)
            .message_contains("an unreadable shard")
            .assert_err(&merge_shard_headers([
                Ok(("s1", header(&["a"]))),
                Err(BunsenError::sys("an unreadable shard")),
            ]));
    }

    /// A checkpoint from loaded resources without an index is the one file.
    #[test]
    fn test_a_single_checkpoint_is_the_one_file() {
        let f = sharded_fixture();
        let single = loaded(vec![("checkpoint", &f.s1)]);
        assert_eq!(
            SafetensorsCheckpoint::from_loaded(&single, "checkpoint").unwrap(),
            SafetensorsCheckpoint::single(&f.s1)
        );
    }

    /// Shards that are not the index's, shards with no index, and no
    /// checkpoint at all are refused.
    #[test]
    fn test_shards_not_the_indexs_are_refused() {
        let f = sharded_fixture();
        let short = loaded(vec![
            ("checkpoint.index", &f.index_path),
            ("checkpoint.00001", &f.s1),
        ]);
        ErrorMatcher::invalid_resource()
            .message_eq("the map's shards are not the ones the index names")
            .details_contains("model-00002-of-00002.safetensors")
            .frame_contains("sharded")
            .assert_err(&SafetensorsCheckpoint::from_loaded(&short, "checkpoint"));
        let no_index = loaded(vec![("checkpoint.00001", &f.s1)]);
        ErrorMatcher::invalid_resource()
            .message_contains("no \"checkpoint.index\"")
            .assert_err(&SafetensorsCheckpoint::from_loaded(&no_index, "checkpoint"));
        let nothing = loaded(vec![("config", &f.index_path)]);
        ErrorMatcher::lookup()
            .has_cause::<LookupError>()
            .assert_err(&SafetensorsCheckpoint::from_loaded(&nothing, "checkpoint"));
    }
}
