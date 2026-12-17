//! Resource sets: named sets of resources, and how two of them fuse.

use alloc::{
    collections::BTreeMap,
    format,
    string::{
        String,
        ToString,
    },
    vec,
    vec::Vec,
};
use std::path::{
    Path,
    PathBuf,
};

use serde::{
    Deserialize,
    Serialize,
};

use crate::{
    data::{
        resources::{
            Resource,
            Source,
        },
        support::not_found,
    },
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ConstraintError,
        LookupError,
        ResultContext,
        Rule,
        WithOkOrPanic,
    },
};

/// How two resource sets combine when a key is in both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fuse {
    /// A repeated key is an error: for authoring, where it is a mistake.
    Strict,

    /// A repeated key takes the right resource set's resource: for an
    /// override.
    Overlay,
}

/// A named set of resources, by key.
///
/// The unit a pretrained is described in, cached by, and fused from. The
/// keys are the kit's; nothing here knows which one is the model. A build's
/// files are one
/// ([`ResolvedBuild::resource_set`](crate::data::catalog::ResolvedBuild::resource_set));
/// [`ResourceSet::given`]
/// is a path as a resource
/// set; [`ResourceCache::load`](super::ResourceCache::load) brings a
/// whole resource set local, as
/// [`LoadedResourceSet`](super::LoadedResourceSet).
///
/// Built from a build catalog's build, deserialized, or assembled at runtime;
/// [`try_validate`](Self::try_validate) checks a hand-built one. Two resource sets
/// [fuse](Self::fuse) by key, with no memory of where a resource came from:
/// [`Fuse::Strict`] for authoring, where a repeated key is a mistake, or
/// [`Fuse::Overlay`] for an override, where the right-hand resource set
/// wins.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceSet {
    /// The resource set's name, for messages.
    pub name: String,

    /// A line for a listing.
    pub description: String,

    /// The license the files are distributed under.
    pub license: Option<String>,

    /// Where the files are published.
    pub origin: Option<String>,

    /// The resources, by key.
    pub resources: BTreeMap<String, Resource>,
}

/// A size in decimal units: `512 B`, `72.1 kB`, `151.1 MB`, `6.17 GB`.
pub fn human_bytes(bytes: u64) -> String {
    let b = bytes as f64;
    if bytes >= 1_000_000_000 {
        format!("{:.2} GB", b / 1e9)
    } else if bytes >= 1_000_000 {
        format!("{:.1} MB", b / 1e6)
    } else if bytes >= 1_000 {
        format!("{:.1} kB", b / 1e3)
    } else {
        format!("{bytes} B")
    }
}

/// The usual short name of a dtype as a resource declares it (`bf16` for
/// `bfloat16`, `f32` for `float32`); a name it doesn't know, as it is.
pub fn short_dtype(dtype: &str) -> &str {
    match dtype {
        "float64" => "f64",
        "float32" => "f32",
        "float16" => "f16",
        "bfloat16" => "bf16",
        other => other,
    }
}

impl ResourceSet {
    /// An empty resource set called `name`.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: String::new(),
            license: None,
            origin: None,
            resources: BTreeMap::new(),
        }
    }

    /// A resource set of one resource: a file on disk already, under `key`.
    /// What a path on a command line becomes.
    pub fn given(
        name: impl Into<String>,
        key: impl Into<String>,
        path: impl Into<PathBuf>,
    ) -> Self {
        Self::new(name).with_resource(Resource::given(key, path))
    }

    /// Adds `resource` under its key, replacing one already there.
    pub fn with_resource(
        mut self,
        resource: Resource,
    ) -> Self {
        self.insert(resource);
        self
    }

    /// Adds `resource` under its key, and returns the one it replaced.
    pub fn insert(
        &mut self,
        resource: Resource,
    ) -> Option<Resource> {
        self.resources.insert(resource.slot.clone(), resource)
    }

    /// The bundle's size in bytes: the sum of its resources' sizes, when
    /// every one is known.
    pub fn size(&self) -> Option<u64> {
        self.resources.values().map(|r| r.size).sum()
    }

    /// The distinct dtypes its resources declare, in key order.
    pub fn dtypes(&self) -> Vec<&str> {
        let mut dtypes = Vec::new();
        for dtype in self.resources.values().filter_map(|r| r.dtype.as_deref()) {
            if !dtypes.contains(&dtype) {
                dtypes.push(dtype);
            }
        }
        dtypes
    }

    /// Whether any resource is in a half-precision float (`bf16`, `f16`,
    /// [`short_dtype`]): a checkpoint that loads widened where the device has
    /// no half dtype.
    pub fn is_half_precision(&self) -> bool {
        self.dtypes()
            .iter()
            .any(|d| matches!(short_dtype(d), "bf16" | "f16"))
    }

    /// Every key, in key order.
    pub fn keys(&self) -> Vec<&str> {
        self.resources.keys().map(String::as_str).collect()
    }

    /// The resources keyed `key` or `key.<part>`, as a resource set of their
    /// own under this resource set's name: a checkpoint that is one file, or
    /// one split across several (`checkpoint.index`, `checkpoint.00001`, ...).
    pub fn family(
        &self,
        key: &str,
    ) -> ResourceSet {
        let prefix = format!("{key}.");
        let mut family = Self::new(self.name.clone());
        family.description.clone_from(&self.description);
        family.license.clone_from(&self.license);
        family.origin.clone_from(&self.origin);
        for (k, resource) in &self.resources {
            if k == key || k.starts_with(&prefix) {
                family.insert(resource.clone());
            }
        }
        family
    }

    /// The number of resources.
    pub fn len(&self) -> usize {
        self.resources.len()
    }

    /// Whether there are no resources.
    pub fn is_empty(&self) -> bool {
        self.resources.is_empty()
    }

    /// The resource called `key`.
    pub fn get(
        &self,
        key: &str,
    ) -> Option<&Resource> {
        self.resources.get(key)
    }

    /// The resource called `key`.
    ///
    /// # Errors
    /// [`Absent`](BunsenErrorCategory::Absent), with a [`LookupError`] naming the
    /// keys there are, under a frame naming the resource set.
    pub fn try_get(
        &self,
        key: &str,
    ) -> BunsenResult<&Resource> {
        self.get(key)
            .ok_or_else(|| not_found(Some(&self.name), "resource", key, &self.keys()))
    }

    /// The checkpoint called `key`: the index of a sharded one
    /// (`{key}.index`) when the set has it, else the one file.
    ///
    /// # Errors
    /// As [`try_get`](Self::try_get), for a set with neither.
    pub fn try_get_checkpoint(
        &self,
        key: &str,
    ) -> BunsenResult<&Resource> {
        match self.get(&alloc::format!("{key}.index")) {
            Some(index) => Ok(index),
            None => self.try_get(key),
        }
    }

    /// Checks the resource set hangs together: every resource validates and
    /// sits under its own key.
    ///
    /// # Errors
    /// [`Constraint`](BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, naming the first problem, under a frame
    /// naming the resource set: a resource filed under a key not its own (a
    /// [`Rule::Relation`] on `ResourceSet.resources`), or one that does not
    /// [validate](Resource::try_validate). The resource set is declared
    /// wrong; a caller that read the declaration from outside the program
    /// passes the blame on
    /// ([`blame_passed`](crate::errors::BunsenError::blame_passed)).
    pub fn try_validate(&self) -> BunsenResult<()> {
        for (key, resource) in &self.resources {
            if key != &resource.slot {
                return Err(BunsenError::from(ConstraintError::new(
                    "ResourceSet",
                    "resources",
                    Rule::Relation {
                        lhs: ("key".to_string(), resource.slot.clone()),
                        op: "==",
                        rhs: ("the key it is filed under".to_string(), key.clone()),
                    },
                ))
                .context(&self.name));
            }
            resource.try_validate().context(&self.name)?;
        }
        Ok(())
    }

    /// [`try_validate`](Self::try_validate), for a resource set known to be
    /// sound.
    ///
    /// # Panics
    ///
    /// With the error's report, when it is not.
    pub fn validate(&self) {
        self.try_validate().ok_or_panic();
    }

    /// The union of this resource set and `other`, by key, keeping this
    /// resource set's name and listing fields.
    ///
    /// # Errors
    /// Under [`Fuse::Strict`], [`Constraint`](BunsenErrorCategory::Constraint), with a
    /// [`LookupError`] for the key in both, under a frame naming the resource
    /// sets: the resource sets were authored to be disjoint.
    pub fn fuse(
        mut self,
        other: Self,
        how: Fuse,
    ) -> BunsenResult<Self> {
        for (key, resource) in other.resources {
            if how == Fuse::Strict && self.resources.contains_key(&key) {
                return Err(BunsenError::from_cause(
                    BunsenErrorCategory::Constraint,
                    LookupError::duplicate("resource", key),
                )
                .context(format!("fusing {} into {}", other.name, self.name)));
            }
            self.resources.insert(key, resource);
        }
        Ok(self)
    }

    /// This resource set with the named resources served from files on disk,
    /// in place: each resource's sources become one local-dir source called
    /// `name` at its file's directory. What a bundle laid out at build time
    /// becomes a provider through.
    ///
    /// # Errors
    /// As [`try_get`](Self::try_get) for a key the resource set lacks;
    /// [`Constraint`](BunsenErrorCategory::Constraint), under a frame naming the resource
    /// set, when a path's file name is not the resource's.
    pub fn try_with_local_files(
        mut self,
        name: &str,
        files: &[(&str, &Path)],
    ) -> BunsenResult<Self> {
        for (key, path) in files {
            let resource = self.try_get(key)?;
            let file_name = path.file_name().map(|n| n.to_string_lossy().into_owned());
            if file_name.as_deref() != Some(resource.file.as_str()) {
                return Err(BunsenError::constraint(format!(
                    "{key} is {}, and {} is not it",
                    resource.file,
                    path.display()
                ))
                .context(&self.name));
            }
            let dir = path.parent().map(Path::to_path_buf);
            let resource = self.resources.get_mut(*key).expect("try_get found it");
            resource.sources = vec![Source::LocalDir {
                name: name.to_string(),
                dir,
            }];
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::{
        LookupProblem,
        testing::{
            ErrorMatcher,
            predicate,
            text,
        },
    };

    /// `try_with_local_files` serves the named resources in place, keeping
    /// their digests and namespaces, and leaves the others untouched.
    #[test]
    fn test_with_local_files_replaces_sources() {
        let map = checkpoint().fuse(vocabulary(), Fuse::Strict).unwrap();
        let bundled = map
            .clone()
            .try_with_local_files(
                "bundled",
                &[("checkpoint", Path::new("/build/out/tiny.en.pt"))],
            )
            .unwrap();
        let r = bundled.get("checkpoint").unwrap();
        assert_eq!(
            r.sources,
            vec![Source::LocalDir {
                name: "bundled".to_string(),
                dir: Some(PathBuf::from("/build/out")),
            }]
        );
        assert_eq!(r.sha256, map.get("checkpoint").unwrap().sha256);
        assert_eq!(r.name, "a");
        assert_eq!(
            bundled.get("vocabulary").unwrap().sources,
            map.get("vocabulary").unwrap().sources,
            "an unnamed resource is untouched"
        );
    }

    /// `try_with_local_files` refuses a file whose name is not the resource's,
    /// naming both, and a key the set does not hold.
    #[test]
    fn test_with_local_files_checks_names() {
        let map = checkpoint().fuse(vocabulary(), Fuse::Strict).unwrap();
        ErrorMatcher::constraint()
            .message_contains("tiny.en.pt")
            .message_contains("other.pt")
            .assert_err(
                &map.clone()
                    .try_with_local_files("bundled", &[("checkpoint", Path::new("/x/other.pt"))]),
            );
        ErrorMatcher::absent()
            .has_cause::<LookupError>()
            .assert_err(
                &map.try_with_local_files("bundled", &[("config", Path::new("/x/config.json"))]),
            );
    }
    use crate::data::resources::GIVEN_NAMESPACE;

    const ABC_SHA256: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    fn upstream_dir() -> Option<PathBuf> {
        Some(PathBuf::from("/home/someone/.cache/whisper"))
    }

    /// A one-file resource set with two sources: a checkpoint, as the
    /// whisper catalog spells one.
    fn checkpoint() -> ResourceSet {
        ResourceSet {
            name: "a/tiny.en.pt".to_string(),
            description: "a checkpoint".to_string(),
            license: Some("MIT".to_string()),
            origin: Some("https://a.example".to_string()),
            resources: BTreeMap::new(),
        }
        .with_resource(Resource {
            size: None,
            dtype: None,
            slot: "checkpoint".to_string(),
            file: "tiny.en.pt".to_string(),
            sha256: Some(ABC_SHA256.to_string()),
            format: Some("pytorch".to_string()),
            name: "a".to_string(),
            sources: vec![
                Source::LocalDir {
                    name: "upstream".to_string(),
                    dir: upstream_dir(),
                },
                Source::Url("https://a.example/models/tiny.en.pt".to_string()),
            ],
        })
    }

    /// A one-file resource set with a mirror and a URL: a vocabulary.
    fn vocabulary() -> ResourceSet {
        ResourceSet::new("a/gpt2.tiktoken").with_resource(Resource {
            size: None,
            dtype: None,
            slot: "vocabulary".to_string(),
            file: "gpt2.tiktoken".to_string(),
            sha256: None,
            format: Some("tiktoken".to_string()),
            name: "a".to_string(),
            sources: vec![
                Source::Url("https://mirror.example/gpt2.tiktoken".to_string()),
                Source::Url("https://raw.example/assets/gpt2.tiktoken".to_string()),
            ],
        })
    }

    /// A bundle answers by key, and validates.
    #[test]
    fn test_accessors() {
        let map = checkpoint();
        assert_eq!(map.name, "a/tiny.en.pt");
        assert_eq!(map.license.as_deref(), Some("MIT"));
        assert_eq!(map.len(), 1);
        assert!(!map.is_empty());
        assert_eq!(map.keys(), ["checkpoint"]);
        assert_eq!(map.get("checkpoint").unwrap().name, "a");
        assert!(map.get("vocabulary").is_none());
        map.validate();
    }

    /// A bundle survives a round trip through JSON.
    #[test]
    fn test_round_trip() {
        let map = checkpoint();
        let json = serde_json::to_string(&map).unwrap();
        assert_eq!(serde_json::from_str::<ResourceSet>(&json).unwrap(), map);
    }

    /// The checkpoint is the shard index when there is one, else the file;
    /// neither is a lookup error naming the keys.
    #[test]
    fn test_try_get_checkpoint() {
        let single = ResourceSet::new("one").with_resource(Resource::given("checkpoint", "/m.st"));
        assert_eq!(
            single.try_get_checkpoint("checkpoint").unwrap().slot,
            "checkpoint"
        );
        let sharded = ResourceSet::new("shards")
            .with_resource(Resource::given("checkpoint.index", "/m.index.json"))
            .with_resource(Resource::given("checkpoint.00001", "/m-1.st"));
        assert_eq!(
            sharded.try_get_checkpoint("checkpoint").unwrap().slot,
            "checkpoint.index"
        );
        ErrorMatcher::absent()
            .assert_err(&ResourceSet::new("none").try_get_checkpoint("checkpoint"));
    }

    /// The checkpoint and vocabulary, each sized (10 and 11 bytes) and
    /// declared `bfloat16`.
    fn sized() -> ResourceSet {
        let mut sized = checkpoint().fuse(vocabulary(), Fuse::Strict).unwrap();
        for (i, r) in sized.resources.values_mut().enumerate() {
            r.size = Some(10 + i as u64);
            r.dtype = Some("bfloat16".to_string());
        }
        sized
    }

    /// A bundle's size is known when every resource's is: the sum, and 0
    /// for an empty bundle.
    #[test]
    fn test_size() {
        let map = checkpoint().fuse(vocabulary(), Fuse::Strict).unwrap();
        assert_eq!(map.size(), None);
        assert_eq!(sized().size(), Some(21));
        assert_eq!(ResourceSet::new("empty").size(), Some(0));
    }

    /// A bundle's dtypes are the distinct ones its resources declare.
    #[test]
    fn test_dtypes() {
        let map = checkpoint().fuse(vocabulary(), Fuse::Strict).unwrap();
        assert!(map.dtypes().is_empty());

        let mut sized = sized();
        assert_eq!(sized.dtypes(), ["bfloat16"]);
        sized.resources.get_mut("vocabulary").unwrap().dtype = Some("float32".to_string());
        assert_eq!(sized.dtypes(), ["bfloat16", "float32"]);
    }

    /// A bundle is half-precision when any resource's dtype is `bf16` or
    /// `f16`, by either spelling; short names are the usual ones.
    #[test]
    fn test_is_half_precision() {
        let map = checkpoint().fuse(vocabulary(), Fuse::Strict).unwrap();
        assert!(!map.is_half_precision());
        let with = |dtype: &str| {
            let mut set = sized();
            for r in set.resources.values_mut() {
                r.dtype = Some(dtype.to_string());
            }
            set
        };
        for dtype in ["bf16", "bfloat16", "f16", "float16"] {
            assert!(with(dtype).is_half_precision(), "{dtype}");
        }
        assert!(!with("float32").is_half_precision());
        assert_eq!(
            ["float64", "float32", "float16", "bfloat16", "int8"].map(short_dtype),
            ["f64", "f32", "f16", "bf16", "int8"]
        );
    }

    /// A strict fuse takes the union and keeps the left resource set's name;
    /// a repeated key is refused and named.
    #[test]
    fn test_fuse_strict() {
        let fused = checkpoint().fuse(vocabulary(), Fuse::Strict).unwrap();
        assert_eq!(fused.name, "a/tiny.en.pt");
        assert_eq!(fused.keys(), ["checkpoint", "vocabulary"]);
        assert_eq!(
            fused.get("vocabulary").unwrap().sources,
            vec![
                Source::Url("https://mirror.example/gpt2.tiktoken".to_string()),
                Source::Url("https://raw.example/assets/gpt2.tiktoken".to_string()),
            ]
        );
        fused.validate();

        ErrorMatcher::constraint()
            .message_eq("duplicate resource \"checkpoint\"")
            .frame_contains("fusing a/tiny.en.pt into a/tiny.en.pt")
            .cause(predicate(
                "a duplicate \"checkpoint\"",
                |c: &LookupError| c.problem == LookupProblem::Duplicate && c.key == "checkpoint",
            ))
            .assert_err(&checkpoint().fuse(checkpoint(), Fuse::Strict));
    }

    /// An overlay lets the right resource set replace: a given path over a
    /// row.
    #[test]
    fn test_fuse_overlay() {
        let row = checkpoint().fuse(vocabulary(), Fuse::Strict).unwrap();
        let overlaid = row
            .fuse(
                ResourceSet::given("flags", "vocabulary", "/mine/vocab.tiktoken"),
                Fuse::Overlay,
            )
            .unwrap();
        assert_eq!(overlaid.name, "a/tiny.en.pt");
        assert_eq!(overlaid.keys(), ["checkpoint", "vocabulary"]);
        let vocab = overlaid.get("vocabulary").unwrap();
        assert_eq!(vocab.name, GIVEN_NAMESPACE);
        assert_eq!(vocab.file, "vocab.tiktoken");
        assert_eq!(vocab.format, None);
        assert_eq!(
            vocab.sources,
            vec![Source::LocalDir {
                name: GIVEN_NAMESPACE.to_string(),
                dir: Some(PathBuf::from("/mine")),
            }]
        );
        overlaid.validate();
    }

    /// A given set holds the one resource; a lookup of another key is an
    /// `Absent` naming the set and the keys there are.
    #[test]
    fn test_given_lookup() {
        let map = ResourceSet::given("flags", "checkpoint", "/models/my.pt");
        assert_eq!(map.keys(), ["checkpoint"]);
        assert_eq!(map.try_get("checkpoint").unwrap().file, "my.pt");
        ErrorMatcher::absent()
            .display(text::eq(
                "flags: no resource \"vocabulary\"; there are: checkpoint",
            ))
            .cause(predicate("candidates: checkpoint", |c: &LookupError| {
                c.candidates == ["checkpoint"]
            }))
            .assert_err(&map.try_get("vocabulary"));
    }

    /// `insert` replaces the resource under the same key, returning the old
    /// one.
    #[test]
    fn test_insert_replaces() {
        let mut map = ResourceSet::given("flags", "checkpoint", "/models/my.pt");
        let replaced = map.insert(Resource::given("checkpoint", "/models/other.pt"));
        assert_eq!(replaced.map(|r| r.file), Some("my.pt".to_string()));
        assert_eq!(map.get("checkpoint").unwrap().file, "other.pt");
    }

    /// An empty set is empty, validates, and a lookup in it names no
    /// candidates.
    #[test]
    fn test_empty_set() {
        let empty = ResourceSet::new("empty");
        assert!(empty.is_empty());
        ErrorMatcher::absent()
            .display(text::eq("empty: no resource \"x\""))
            .assert_err(&empty.try_get("x"));
        empty.validate();
    }

    /// A hand-built resource set is checked: a resource filed under the
    /// wrong key, or one that does not validate itself, is named with the
    /// resource set.
    #[test]
    fn test_validate_names_the_problem() {
        let mut misfiled = ResourceSet::new("m");
        misfiled.resources.insert(
            "vocabulary".to_string(),
            Resource::given("checkpoint", "/x.pt"),
        );
        ErrorMatcher::constraint()
            .display(text::eq(
                "m: ResourceSet.resources: key (checkpoint) must be == the key it is \
                 filed under (vocabulary)",
            ))
            .has_cause::<ConstraintError>()
            .assert_err(&misfiled.try_validate());

        let mut no_source = ResourceSet::given("m", "checkpoint", "/x.pt");
        no_source
            .resources
            .get_mut("checkpoint")
            .unwrap()
            .sources
            .clear();
        ErrorMatcher::constraint()
            .display(text::eq(
                "m: checkpoint: Resource.sources: must not be zero or empty",
            ))
            .has_cause::<ConstraintError>()
            .assert_err(&no_source.try_validate());
    }
}
