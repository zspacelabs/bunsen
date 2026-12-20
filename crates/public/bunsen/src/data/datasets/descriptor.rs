//! Shard-set descriptors: what a shard set is.

use alloc::{
    collections::BTreeSet,
    fmt,
    string::String,
    vec::Vec,
};

use burn::tensor::Slice;
use serde::{
    Deserialize,
    Serialize,
};

use crate::{
    data::{
        catalog::{
            ProcessCatalog,
            ResolvedBuild,
            document::ResourceSource,
        },
        resources::{
            Resource,
            ResourceSet,
            Source,
            hub::{
                HUB_ORIGIN,
                HubRepo,
            },
            is_sha256_hex,
        },
    },
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenResult,
        ConstraintError,
        LookupError,
        ResultContext,
        Rule,
        WithOkOrPanic,
    },
};

/// The placeholder a shard template carries for the zero-padded index.
pub const INDEX_PLACEHOLDER: &str = "{index}";

/// A shard's number within its set: `0..count`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ShardId(pub usize);

impl From<usize> for ShardId {
    fn from(index: usize) -> Self {
        Self(index)
    }
}

impl fmt::Display for ShardId {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// How a set's shards are pinned.
///
/// [`Unpinned`](Self::Unpinned): a fetched shard is checked against its
/// `Content-Length` alone. [`Table`](Self::Table): one SHA-256 per shard,
/// which the fetch verifies as the bytes land. A listing fetched from the
/// source is the planned addition, which is why this is `#[non_exhaustive]`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ShardDigests {
    /// No digests: a shard is trusted on its length.
    #[default]
    Unpinned,

    /// One lowercase hex SHA-256 per shard, index-ordered.
    Table(Vec<String>),
}

/// A shard set: what it is, and how its shards are named and reached.
///
/// Its name, where its shards come from, how they are named and numbered,
/// and whether they are pinned. A view of a catalog build's templated
/// [`SHARDS`](super::SHARDS) resource ([`try_from_build`](Self::try_from_build),
/// [`try_from_builtin`](Self::try_from_builtin)), deserialized, or assembled at
/// runtime; [`try_validate`](Self::try_validate) checks a hand-built one.
/// [`select`](Self::select) turns slices into shard ids. A
/// [`ShardSet`](super::ShardSet) binds the descriptor to a directory and brings
/// its shards in, and [`to_resource_set`](Self::to_resource_set) makes a
/// selection of shards a [`ResourceSet`], for a pretrained row that fuses a
/// shard set in.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardSetDescriptor {
    /// The set's name: its build's full name
    /// (`karpathy/fineweb-edu-100b-shuffle`).
    pub name: String,

    /// What the set is.
    pub description: String,

    /// The data's license.
    pub license: Option<String>,

    /// Where the set is published.
    pub origin: Option<String>,

    /// Base URLs the shard file name is appended to: mirrors, tried in order.
    pub base_urls: Vec<String>,

    /// The shard file name, with [`INDEX_PLACEHOLDER`] where the index goes.
    pub template: String,

    /// The zero-padded width of the index in a file name.
    pub index_width: usize,

    /// How many shards there are: ids are `0..count`.
    pub count: usize,

    /// The shards' format, as a label (`"parquet"`).
    pub format: String,

    /// How the shards are pinned.
    pub digests: ShardDigests,
}

impl ShardSetDescriptor {
    /// The shard set `build` is: its [`SHARDS`](super::SHARDS) slot's
    /// templated resource, its files had from each of the resource's Hub
    /// repos (at each of the build's Hub mirrors) and base URLs in order,
    /// pinned when the catalog lists the files (`$shards`), and named for the
    /// build.
    ///
    /// # Errors
    /// Under a frame naming the build, blamed on the
    /// [`User`](crate::errors::BunsenBlame::User), who wrote the catalog:
    /// [`Absent`](crate::errors::BunsenErrorCategory::Absent) for a build with no
    /// such slot; [`Constraint`](crate::errors::BunsenErrorCategory::Constraint),
    /// with a [`ConstraintError`] cause, for a resource that isn't templated
    /// (no `$count` or `$index_width`), and as
    /// [`try_validate`](Self::try_validate) for one with no Hub repo or base
    /// URL.
    pub fn try_from_build(build: &ResolvedBuild) -> BunsenResult<Self> {
        let name = build.name.to_string();
        let bound = build.resources.get(super::SHARDS).ok_or_else(|| {
            BunsenError::absent(LookupError::missing("resource slot", super::SHARDS)).context(&name)
        })?;
        let entry = &bound.entry;
        let (Some(index_width), Some(count)) = (entry.index_width, entry.count) else {
            return Err(BunsenError::from(ConstraintError::custom(
                "ShardSetDescriptor::try_from_build",
                super::SHARDS,
                "is not a templated set of files: it needs `$count` and `$index_width`",
            ))
            .with_blame(BunsenBlame::User)
            .context(&name));
        };
        let origins: Vec<&str> = if build.hub_origins.is_empty() {
            vec![HUB_ORIGIN]
        } else {
            build.hub_origins.iter().map(String::as_str).collect()
        };
        let base_urls = entry
            .sources
            .iter()
            .flat_map(|source| match source {
                ResourceSource::Hub {
                    repo,
                    revision,
                    dataset,
                } => {
                    let hub = HubRepo::new(repo.as_str(), revision.as_str());
                    let hub = if *dataset { hub.dataset() } else { hub };
                    origins
                        .iter()
                        .map(|origin| {
                            hub.file_url_at(origin, "")
                                .trim_end_matches('/')
                                .to_string()
                        })
                        .collect()
                }
                ResourceSource::BaseUrl(base) => vec![base.clone()],
                ResourceSource::Url(_) | ResourceSource::LocalDir { .. } => Vec::new(),
            })
            .collect();
        let digests = match entry
            .shards
            .iter()
            .map(|s| s.sha256.clone())
            .collect::<Option<Vec<_>>>()
        {
            Some(table) if !table.is_empty() => ShardDigests::Table(table),
            _ => ShardDigests::Unpinned,
        };
        let descriptor = Self {
            name,
            description: build.description.clone(),
            license: build.license.clone(),
            origin: build.origin.clone(),
            base_urls,
            template: entry.file.clone(),
            index_width,
            count,
            format: entry.format.clone(),
            digests,
        };
        descriptor.try_validate().blame_passed(BunsenBlame::User)?;
        Ok(descriptor)
    }

    /// [`try_from_build`](Self::try_from_build), for a build known to be a
    /// shard set.
    ///
    /// # Panics
    ///
    /// With the error's report, when it is not.
    pub fn from_build(build: &ResolvedBuild) -> Self {
        Self::try_from_build(build).ok_or_panic()
    }

    /// The shard set the built-in catalog's build `name` is
    /// ([`try_from_build`](Self::try_from_build)), by any spelling the catalog's
    /// lookups take (`fineweb-edu-100b-shuffle`).
    ///
    /// # Errors
    /// As [`ProcessCatalog::build`] and [`try_from_build`](Self::try_from_build).
    pub fn try_from_builtin(name: &str) -> BunsenResult<Self> {
        Self::try_from_build(ProcessCatalog::get()?.build(name)?)
    }

    /// [`try_from_builtin`](Self::try_from_builtin), for a name known to be a
    /// shard set in the built-in catalog.
    ///
    /// # Panics
    ///
    /// With the error's report, when it is not.
    pub fn from_builtin(name: &str) -> Self {
        Self::try_from_builtin(name).ok_or_panic()
    }

    /// Checks the descriptor hangs together: a template with exactly one
    /// [`INDEX_PLACEHOLDER`], at least one base URL, at least one shard, and,
    /// when pinned, one digest of 64 lowercase hex digits per shard.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause on `ShardSetDescriptor` naming the first
    /// field at fault (`template`, `base_urls`, `count`, `digests`, or one
    /// shard's `digests[i]`), under a frame naming the set. A descriptor
    /// read from outside the program is the reader's to pass the blame on
    /// ([`blame_passed`](crate::errors::ResultContext::blame_passed)).
    pub fn try_validate(&self) -> BunsenResult<()> {
        self.try_validate_fields().context(&self.name)
    }

    /// [`try_validate`](Self::try_validate), for a descriptor known to be
    /// sound.
    ///
    /// # Panics
    ///
    /// With the error's report, when it is not.
    pub fn validate(&self) {
        self.try_validate().ok_or_panic();
    }

    /// [`try_validate`](Self::try_validate), without the frame.
    fn try_validate_fields(&self) -> BunsenResult<()> {
        const OWNER: &str = "ShardSetDescriptor";
        let placeholders = self.template.matches(INDEX_PLACEHOLDER).count();
        if placeholders != 1 {
            return Err(ConstraintError::custom(
                OWNER,
                "template",
                format!(
                    "{:?} must contain {INDEX_PLACEHOLDER} exactly once, not {placeholders} times",
                    self.template
                ),
            )
            .into());
        }
        if self.base_urls.is_empty() {
            return Err(ConstraintError::zero_or_empty(OWNER, "base_urls").into());
        }
        if self.count == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "count").into());
        }
        if let ShardDigests::Table(table) = &self.digests {
            if table.len() != self.count {
                return Err(ConstraintError::new(
                    OWNER,
                    "digests",
                    Rule::Relation {
                        lhs: ("digests.len()".to_string(), table.len().to_string()),
                        op: "==",
                        rhs: ("count".to_string(), self.count.to_string()),
                    },
                )
                .into());
            }
            if let Some((i, bad)) = table.iter().enumerate().find(|(_, d)| !is_sha256_hex(d)) {
                return Err(ConstraintError::custom(
                    OWNER,
                    format!("digests[{i}]"),
                    format!("{bad:?} is not 64 lowercase hex digits"),
                )
                .into());
            }
        }
        Ok(())
    }

    /// `true` when fetched shards are checked against a digest.
    pub fn is_pinned(&self) -> bool {
        !matches!(self.digests, ShardDigests::Unpinned)
    }

    /// Every id, in order.
    pub fn ids(&self) -> impl Iterator<Item = ShardId> {
        (0..self.count).map(ShardId)
    }

    /// `true` when `id` is within the set.
    pub fn contains(
        &self,
        id: ShardId,
    ) -> bool {
        id.0 < self.count
    }

    /// The file name of shard `id`: the template with the zero-padded index.
    pub fn file_name(
        &self,
        id: ShardId,
    ) -> String {
        let index = format!("{:0width$}", id.0, width = self.index_width);
        self.template.replace(INDEX_PLACEHOLDER, &index)
    }

    /// The id a file name spells, when it is one of this set's.
    pub fn parse_file_name(
        &self,
        file_name: &str,
    ) -> Option<ShardId> {
        let (prefix, suffix) = self.template.split_once(INDEX_PLACEHOLDER)?;
        let digits = file_name.strip_prefix(prefix)?.strip_suffix(suffix)?;
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let index: usize = digits.parse().ok()?;
        (index < self.count).then_some(ShardId(index))
    }

    /// Where shard `id` can be fetched from: one URL per base URL, in order.
    pub fn urls(
        &self,
        id: ShardId,
    ) -> Vec<String> {
        let file_name = self.file_name(id);
        self.base_urls
            .iter()
            .map(|base| format!("{}/{file_name}", base.trim_end_matches('/')))
            .collect()
    }

    /// The lowercase hex SHA-256 shard `id` must have, when the set is pinned.
    pub fn digest(
        &self,
        id: ShardId,
    ) -> Option<&str> {
        match &self.digests {
            ShardDigests::Unpinned => None,
            ShardDigests::Table(table) => table.get(id.0).map(String::as_str),
        }
    }

    /// The shards `ids` name as a resource set: one resource per shard,
    /// keyed by its file name, pinned by the table when the set is, labeled
    /// by the set's format, under the set's name as its namespace, and
    /// reachable from every base URL in order. What a pretrained row fuses a
    /// shard set in as, and what the resource cache's `load` brings in
    /// together.
    ///
    /// # Errors
    /// [`Absent`](crate::errors::BunsenErrorCategory::Absent), with a
    /// [`LookupError`] cause, for an id outside the set.
    pub fn to_resource_set(
        &self,
        ids: &[ShardId],
    ) -> BunsenResult<ResourceSet> {
        let mut map = ResourceSet::new(&self.name);
        map.description = self.description.clone();
        map.license = self.license.clone();
        map.origin = self.origin.clone();
        for &id in ids {
            if !self.contains(id) {
                return Err(BunsenError::absent(LookupError::out_of_range(
                    "shard", id, self.count,
                ))
                .context(&self.name));
            }
            let file = self.file_name(id);
            map.insert(Resource {
                size: None,
                dtype: None,
                slot: file.clone(),
                file,
                sha256: self.digest(id).map(str::to_string),
                format: Some(self.format.clone()),
                name: self.name.clone(),
                sources: self.urls(id).into_iter().map(Source::Url).collect(),
            });
        }
        Ok(map)
    }

    /// The ids `slices` name, sorted and without repeats.
    ///
    /// Each slice is resolved against [`count`](Self::count): a negative
    /// bound counts from the end, an open end is the end. Steps must be
    /// positive.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), under a frame
    /// naming the set: with a [`ConstraintError`] cause for a bound outside
    /// `-count..=count`, or for a reversed slice.
    pub fn select(
        &self,
        slices: &[Slice],
    ) -> BunsenResult<Vec<ShardId>> {
        let count = self.count;
        let resolve = |bound: isize| -> BunsenResult<usize> {
            let resolved = if bound < 0 {
                count as isize + bound
            } else {
                bound
            };
            if resolved < 0 || resolved > count as isize {
                return Err(BunsenError::from(ConstraintError::out_of_range(
                    "ShardSetDescriptor::select",
                    "slices",
                    format!("shard index {bound}"),
                    format!("-{count}..={count}"),
                ))
                .context(&self.name));
            }
            Ok(resolved as usize)
        };

        let mut ids = BTreeSet::new();
        for slice in slices {
            if slice.is_reversed() {
                return Err(BunsenError::constraint(format!(
                    "shard slice {slice} is reversed; shards are selected in order"
                ))
                .context(&self.name));
            }
            let start = resolve(slice.start)?;
            let end = match slice.end {
                Some(end) => resolve(end)?,
                None => count,
            };
            let step = slice.step().unsigned_abs().max(1);
            ids.extend((start..end).step_by(step).map(ShardId));
        }
        Ok(ids.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::catalog::BunsenCatalogStack,
        errors::{
            LookupProblem,
            testing::{
                ErrorMatcher,
                predicate,
            },
        },
    };

    pub(crate) fn tiny() -> ShardSetDescriptor {
        ShardSetDescriptor {
            name: "tiny".into(),
            description: "a tiny set".into(),
            license: Some("CC0".into()),
            origin: Some("https://example.invalid/tiny".into()),
            base_urls: vec![
                "https://a.example/tiny/".into(),
                "https://b.example/mirror".into(),
            ],
            template: "shard_{index}.bin".into(),
            index_width: 3,
            count: 12,
            format: "bin".into(),
            digests: ShardDigests::Unpinned,
        }
    }

    /// Twelve digests for `tiny`, all the same and all well formed.
    static TINY_SHA256: [&str; 12] =
        ["ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"; 12];

    fn tiny_pinned() -> ShardSetDescriptor {
        ShardSetDescriptor {
            digests: ShardDigests::Table(TINY_SHA256.iter().map(|d| d.to_string()).collect()),
            ..tiny()
        }
    }

    /// A table pins every shard: it converts, validates, serializes, and
    /// answers `digest` by index; a short or malformed table is refused.
    #[test]
    fn test_table_digests() {
        let d = tiny_pinned();
        assert!(d.is_pinned());
        assert!(!tiny().is_pinned());
        assert_eq!(
            d.digests,
            ShardDigests::Table(vec![TINY_SHA256[0].to_string(); 12])
        );
        assert_eq!(d.digest(ShardId(0)), Some(TINY_SHA256[0]));
        assert_eq!(d.digest(ShardId(11)), Some(TINY_SHA256[11]));
        assert_eq!(d.digest(ShardId(12)), None);
        d.validate();
        let json = serde_json::to_string(&d).unwrap();
        assert_eq!(
            serde_json::from_str::<ShardSetDescriptor>(&json).unwrap(),
            d
        );

        let mut short = d.clone();
        short.digests = ShardDigests::Table(vec![TINY_SHA256[0].to_string(); 11]);
        ErrorMatcher::constraint()
            .display_contains(
                "tiny: ShardSetDescriptor.digests: digests.len() (11) must be == count (12)",
            )
            .cause(predicate("the digests field", |c: &ConstraintError| {
                c.field == "digests"
            }))
            .assert_err(&short.try_validate());

        let mut bad = d.clone();
        let mut table = vec![TINY_SHA256[0].to_string(); 12];
        table[3] = TINY_SHA256[0].to_uppercase();
        bad.digests = ShardDigests::Table(table);
        ErrorMatcher::constraint()
            .message_contains("is not 64 lowercase hex digits")
            .frame_contains("tiny")
            .cause(predicate("shard 3's digest", |c: &ConstraintError| {
                c.field == "digests[3]"
            }))
            .assert_err(&bad.try_validate());
    }

    /// A descriptor serializes and reads back as itself.
    #[test]
    fn test_serde_round_trip() {
        let d = tiny();
        d.validate();
        let json = serde_json::to_string(&d).unwrap();
        assert_eq!(
            serde_json::from_str::<ShardSetDescriptor>(&json).unwrap(),
            d
        );
    }

    /// The built-in catalog's fineweb-edu build is a pinned set of 1823
    /// shards at its revision of the Hub's dataset repo.
    #[test]
    fn test_a_builtin_build_is_a_shard_set() {
        let d = ShardSetDescriptor::from_builtin("fineweb-edu-100b-shuffle");
        assert_eq!(d.name, "karpathy/fineweb-edu-100b-shuffle");
        assert_eq!(d.count, 1823);
        assert_eq!(d.format, "parquet");
        assert_eq!(d.file_name(ShardId(7)), "shard_00007.parquet");
        assert_eq!(
            d.base_urls,
            [
                "https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle/resolve/4c8f30d6756da75362432a4d5569e1b229263b71"
            ]
        );
        assert!(d.is_pinned());
        assert_eq!(
            d.digest(ShardId(0)),
            Some("6a3450ea745ee6b6830c09819c0f2c72682eba443022de595bcb50ceb3092c22")
        );
        ErrorMatcher::absent()
            .assert_err(&ShardSetDescriptor::try_from_builtin("openai/whisper/tiny"));
    }

    /// A build whose `shards` resource is not a templated set of files breaks
    /// a rule of the catalog its author wrote, so the error is the user's.
    #[test]
    fn test_from_build_blames_the_catalog() {
        let mut stack = BunsenCatalogStack::new();
        stack
            .push_yaml(
                "prelude",
                r#"
$formats:
  parquet: { $description: "A parquet table.", $files: ["*.parquet"] }
$contracts:
  demo-shards:
    $kind: contract
    $description: "Shards."
    $resources:
      shards: { $format: [parquet] }
template_class_root: { $kind: template_class, $description: "The root." }
"#,
            )
            .unwrap();
        stack
            .push_yaml(
                "datasets",
                r#"
demo:
  $kind: namespace
  $description: "Demo."
  flat:
    $kind: build
    $description: "One file, not a set."
    $contract: demo-shards
    $resources: { shards: shards }
    shards:
      $kind: resource
      $file: one.parquet
      $format: parquet
      $sources:
        - $base_url: https://data.example/flat
"#,
            )
            .unwrap();
        let build = stack
            .resolve_build(&stack.find_build("flat").unwrap())
            .unwrap();
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .frame_contains("demo/flat")
            .cause(predicate("the build's shards", |c: &ConstraintError| {
                c.owner == "ShardSetDescriptor::try_from_build" && c.field == "shards"
            }))
            .assert_err(&ShardSetDescriptor::try_from_build(&build));
    }

    /// `try_validate` refuses a template without exactly one `{index}` as a
    /// constraint on the template, and an empty base URL list or a zero count
    /// as a zero-or-empty constraint on that field, framed by the set's name.
    #[test]
    fn test_validate_names_the_problem() {
        let mut d = tiny();
        d.template = "shard.bin".to_string();
        ErrorMatcher::constraint()
            .message_contains("exactly once")
            .cause(predicate("the template field", |c: &ConstraintError| {
                c.owner == "ShardSetDescriptor" && c.field == "template"
            }))
            .assert_err(&d.try_validate());
        d.template = "{index}-{index}".to_string();
        ErrorMatcher::constraint()
            .message_contains("not 2 times")
            .assert_err(&d.try_validate());

        let zero_or_empty = |field: &'static str| {
            ErrorMatcher::constraint()
                .frame_contains("tiny")
                .cause(predicate(field, move |c: &ConstraintError| {
                    c.field == field && c.rule == Rule::ZeroOrEmpty
                }))
        };

        let mut d = tiny();
        d.base_urls.clear();
        zero_or_empty("base_urls").assert_err(&d.try_validate());

        let mut d = tiny();
        d.count = 0;
        zero_or_empty("count").assert_err(&d.try_validate());
    }

    /// A shard's file name is the template with its zero-padded index, with one
    /// URL per base in order; `parse_file_name` reads back an index within the
    /// count, padded or not, and nothing else; `ids` and `contains` cover
    /// `0..count`.
    #[test]
    fn test_names_and_urls() {
        let d = tiny();
        assert_eq!(d.file_name(ShardId(0)), "shard_000.bin");
        assert_eq!(d.file_name(ShardId(11)), "shard_011.bin");
        assert_eq!(
            d.urls(ShardId(7)),
            vec![
                "https://a.example/tiny/shard_007.bin",
                "https://b.example/mirror/shard_007.bin",
            ]
        );
        assert_eq!(d.digest(ShardId(7)), None);
        assert_eq!(ShardId(7).to_string(), "7");
        assert_eq!(ShardId::from(3), ShardId(3));

        assert_eq!(d.parse_file_name("shard_007.bin"), Some(ShardId(7)));
        assert_eq!(d.parse_file_name("shard_7.bin"), Some(ShardId(7)));
        assert_eq!(d.parse_file_name("shard_012.bin"), None, "past count");
        assert_eq!(d.parse_file_name("shard_.bin"), None);
        assert_eq!(d.parse_file_name("shard_0x7.bin"), None);
        assert_eq!(d.parse_file_name("other_007.bin"), None);
        assert_eq!(d.parse_file_name("shard_007.bin.partial"), None);

        assert!(d.contains(ShardId(11)));
        assert!(!d.contains(ShardId(12)));
        assert_eq!(d.ids().count(), 12);
        assert_eq!(d.ids().last(), Some(ShardId(11)));
    }

    /// `select` resolves slices, open, negative, stepped, or empty at the end,
    /// to ids in order without repeats; an index past either end, or a reversed
    /// slice, is refused as `Constraint`.
    #[test]
    fn test_select_resolves_slices_in_order_without_repeats() {
        let d = tiny();
        let ids = |v: &[usize]| v.iter().copied().map(ShardId).collect::<Vec<_>>();

        assert_eq!(d.select(&[]).unwrap(), ids(&[]));
        assert_eq!(d.select(&[Slice::index(3)]).unwrap(), ids(&[3]));
        assert_eq!(
            d.select(&[Slice::from(..3), Slice::index(1)]).unwrap(),
            ids(&[0, 1, 2])
        );
        assert_eq!(d.select(&[Slice::from(9..)]).unwrap(), ids(&[9, 10, 11]));
        assert_eq!(d.select(&[Slice::from(-2..)]).unwrap(), ids(&[10, 11]));
        assert_eq!(
            d.select(&[Slice::from_range_stepped(0..12, 5)]).unwrap(),
            ids(&[0, 5, 10])
        );
        assert_eq!(d.select(&[Slice::from(..)]).unwrap().len(), 12);
        assert_eq!(
            d.select(&[Slice::from(12..)]).unwrap(),
            ids(&[]),
            "empty at the end"
        );

        let out_of_range = ErrorMatcher::constraint()
            .frame_contains("tiny")
            .has_cause::<ConstraintError>();
        out_of_range
            .message_contains("shard index 13 is outside -12..=12")
            .assert_err(&d.select(&[Slice::from(..13)]));
        ErrorMatcher::constraint()
            .message_contains("shard index -13 is outside -12..=12")
            .assert_err(&d.select(&[Slice::from(-13..)]));
        ErrorMatcher::constraint()
            .message_contains("is reversed")
            .assert_err(&d.select(&[Slice::with_step(5, Some(0), -1)]));
    }

    /// The shards a slice names, as a map: keyed by file name, pinned when
    /// the set is, labeled by the format, one URL per base in order.
    #[test]
    fn test_to_resource_set() {
        let d = tiny_pinned();
        let ids = d.select(&[Slice::from(..2)]).unwrap();
        let map = d.to_resource_set(&ids).unwrap();
        assert_eq!(map.name, "tiny");
        assert_eq!(map.description, "a tiny set");
        assert_eq!(map.license.as_deref(), Some("CC0"));
        assert_eq!(map.keys(), ["shard_000.bin", "shard_001.bin"]);
        let r = map.get("shard_001.bin").unwrap();
        assert_eq!(r.file, "shard_001.bin");
        assert_eq!(r.sha256.as_deref(), Some(TINY_SHA256[1]));
        assert_eq!(r.format.as_deref(), Some("bin"));
        assert_eq!(r.name, "tiny");
        assert_eq!(
            r.urls(),
            [
                "https://a.example/tiny/shard_001.bin",
                "https://b.example/mirror/shard_001.bin",
            ]
        );
        map.validate();

        let unpinned = tiny().to_resource_set(&[ShardId(3)]).unwrap();
        assert!(unpinned.get("shard_003.bin").unwrap().sha256.is_none());
        assert_eq!(unpinned.len(), 1);

        ErrorMatcher::absent()
            .display_contains("tiny: shard 12 is out of range; there are 12")
            .cause(predicate("shard 12 of 12", |l: &LookupError| {
                l.problem == LookupProblem::OutOfRange { len: 12 }
            }))
            .assert_err(&d.to_resource_set(&[ShardId(12)]));
    }

    /// The same index named twice is selected once.
    #[test]
    fn test_select_is_ordered_without_repeats_twice_over() {
        let d = tiny();
        let ids = |v: &[usize]| v.iter().copied().map(ShardId).collect::<Vec<_>>();
        assert_eq!(
            d.select(&[Slice::index(1), Slice::index(1)]).unwrap(),
            ids(&[1])
        );
    }
}
