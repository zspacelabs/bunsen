//! A build at one of its other revisions: `row@revision`.
//!
//! A build's `$revisions` ([`RevisionTable`]) names commits of one Hub repo,
//! a checkpoint suite's training checkpoints say.
//! [`ResolvedBuild::at_revision`] is the build at one of them: every bound
//! resource had from that repo moves to the commit, its other sources are
//! dropped (they serve the row's own revision's bytes), and its files are
//! pinned from the Hub's listing at the commit, or left unpinned.
//!
//! **A revision differs from its row only in its files.** Its presets, tags,
//! contract, arguments and license are the row's. A kit that reads the
//! checkpoint's `config.json` at load reads the revision's own.
//!
//! An unpinned file at a revision is cached under a name of its own,
//! `<resource>@<revision>`, as the cache keeps one unpinned copy per name; a
//! pinned one keeps its resource's name, and is shared across revisions by
//! its digest.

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

#[cfg(feature = "cache")]
use crate::{
    data::resources::ResourceCache,
    errors::ResultContext,
};
use crate::{
    data::{
        catalog::{
            ResolvedBuild,
            document::{
                ResourceEntry,
                ResourceSource,
                RevisionTable,
            },
            error::{
                CatalogRule,
                catalog_error,
            },
            resolve::ResolvedResource,
        },
        resources::{
            Resource,
            Source,
            hub::{
                HUB_ORIGIN,
                HubEntry,
                HubRepo,
            },
        },
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
};

/// The character that splits a request's build from its revision:
/// `olmicro-275m-base@stage1-step0100000`. Catalog names never hold it.
pub const REVISION_SEP: char = '@';

/// `name` split into the build's name and the revision it asks for, if any:
/// `a/b@rev` is `("a/b", Some("rev"))`.
pub fn split_revision(name: &str) -> (&str, Option<&str>) {
    match name.split_once(REVISION_SEP) {
        Some((build, revision)) => (build, Some(revision)),
        None => (name, None),
    }
}

/// Whether `name` is a revision name: ASCII letters, digits, `-`, `_` and
/// `.`, as a checkpoint suite's Hub branch is (`stage1-step0100000`,
/// `step143000`); not `main`, which is the row's own.
pub fn is_revision_name(name: &str) -> bool {
    !name.is_empty()
        && name != "main"
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// Whether `commit` is a full commit id: 40 hex digits.
fn is_commit(commit: &str) -> bool {
    commit.len() == 40 && commit.chars().all(|c| c.is_ascii_hexdigit())
}

/// Whether a resource is had from `repo` on the Hub, so a revision moves it.
fn moves(
    entry: &ResourceEntry,
    repo: &str,
) -> bool {
    entry
        .sources
        .iter()
        .any(|s| matches!(s, ResourceSource::Hub { repo: r, .. } if r == repo))
}

impl RevisionTable {
    /// The table's problems, against the resources its build binds: a
    /// revision name or commit that is not one, a repo none of them is had
    /// from.
    pub fn check(
        &self,
        resources: &BTreeMap<String, ResolvedResource>,
    ) -> Vec<BunsenError> {
        let mut errors = Vec::new();
        if !resources.values().any(|r| moves(&r.entry, &self.repo)) {
            errors.push(catalog_error(
                CatalogRule::Dependency,
                format!(
                    "`$revisions` moves `{}`, and no resource the build binds is had from that \
                     repo",
                    self.repo
                ),
            ));
        }
        for (name, commit) in &self.at {
            if !is_revision_name(name) {
                errors.push(catalog_error(
                    CatalogRule::Name,
                    format!("`{name}` is not a revision name"),
                ));
            }
            if !is_commit(commit) {
                errors.push(catalog_error(
                    CatalogRule::Structure,
                    format!("the revision `{name}`: `{commit}` is not a commit"),
                ));
            }
        }
        errors
    }
}

impl ResolvedBuild {
    /// The names of its other revisions, in name order.
    pub fn revision_names(&self) -> Vec<&str> {
        self.revisions
            .as_ref()
            .map(|t| t.at.keys().map(String::as_str).collect())
            .unwrap_or_default()
    }

    /// Its revision table, and the commit of its revision `revision`.
    ///
    /// # Errors
    /// [`Lookup`](crate::errors::BunsenErrorKind::Lookup) for a build with
    /// no such revision, naming how many it has and the first and last.
    pub fn revision_commit(
        &self,
        revision: &str,
    ) -> BunsenResult<(&RevisionTable, &str)> {
        let table = self.revisions.as_ref().ok_or_else(|| {
            catalog_error(
                CatalogRule::Lookup,
                format!("{} has no other revisions", self.name),
            )
        })?;
        let commit = table.at.get(revision).ok_or_else(|| {
            let names = self.revision_names();
            catalog_error(
                CatalogRule::Lookup,
                format!(
                    "{} has no revision `{revision}`; it has {} ({} .. {})",
                    self.name,
                    names.len(),
                    names.first().unwrap_or(&""),
                    names.last().unwrap_or(&""),
                ),
            )
        })?;
        Ok((table, commit))
    }

    /// The build at its revision `revision`: each resource had from the
    /// table's repo moved to the revision's commit, its other sources
    /// dropped, and its files and shards pinned by `listing` (the Hub's
    /// listing at the commit, which gives an LFS file's sha256 and size), or,
    /// with no listing, unpinned: what a lookup that fetches nothing needs (a
    /// row's presets, which family has it), and what
    /// [`resolve_revision`](Self::resolve_revision) pins before a load.
    ///
    /// # Errors
    /// As [`revision_commit`](Self::revision_commit); and
    /// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource)
    /// for a sharded resource whose shards a `listing` does not pin: a shard
    /// the commit does not have.
    pub fn at_revision(
        &self,
        revision: &str,
        listing: Option<&[HubEntry]>,
    ) -> BunsenResult<ResolvedBuild> {
        let (table, commit) = self.revision_commit(revision)?;
        let pin_of = |file: &str| {
            listing
                .and_then(|l| l.iter().find(|e| e.is_file() && e.path == file))
                .and_then(|e| e.sha256().map(|sha| (sha, e.file_size())))
        };
        let mut out = self.clone();
        out.revision = Some(revision.to_string());
        for (slot, bound) in &mut out.resources {
            if !moves(&bound.entry, &table.repo) {
                continue;
            }
            let entry = &mut bound.entry;
            entry.sources = entry
                .sources
                .iter()
                .filter_map(|s| match s {
                    ResourceSource::Hub { repo, dataset, .. } if *repo == table.repo => {
                        Some(ResourceSource::Hub {
                            repo: repo.clone(),
                            revision: commit.to_string(),
                            dataset: *dataset,
                        })
                    }
                    // Another repo's file stays; a mirror, URL or local dir
                    // serves the row's own revision's bytes.
                    ResourceSource::Hub { .. } => Some(s.clone()),
                    _ => None,
                })
                .collect();
            let (sha256, size) = pin_of(&entry.file).unzip();
            entry.sha256 = sha256;
            entry.size = size;
            for shard in &mut entry.shards {
                shard.sources.clear();
                let pin = pin_of(&shard.file);
                if listing.is_some() && pin.is_none() {
                    return Err(BunsenError::invalid_resource(format!(
                        "{}@{revision}: the Hub's listing at {commit} does not pin the shard {} \
                         of `{slot}`",
                        self.name, shard.file
                    )));
                }
                (shard.sha256, shard.size) = pin.unzip();
            }
        }
        Ok(out)
    }

    /// The Hub's listing at its revision `revision`'s commit, as a
    /// resource: the tree API's JSON, unpinned, a URL per Hub origin in
    /// order, named `<row>/listing`, its file named for the repo and the
    /// commit. Where [`at_revision`](Self::at_revision)'s pins are read from.
    ///
    /// # Errors
    /// As [`revision_commit`](Self::revision_commit).
    pub fn revision_listing(
        &self,
        revision: &str,
    ) -> BunsenResult<Resource> {
        let (table, commit) = self.revision_commit(revision)?;
        let hub = HubRepo::new(table.repo.as_str(), commit);
        let origins = if self.hub_origins.is_empty() {
            vec![HUB_ORIGIN.to_string()]
        } else {
            self.hub_origins.clone()
        };
        Ok(Resource {
            slot: "listing".to_string(),
            file: format!("{}--{commit}.json", table.repo.replace('/', "--")),
            sha256: None,
            format: Some("json".to_string()),
            size: None,
            dtype: None,
            name: format!("{}/listing", self.name),
            sources: origins
                .iter()
                .map(|o| Source::Url(hub.tree_url_at(o)))
                .collect(),
        })
    }

    /// The build at its revision `revision`, pinned: as
    /// [`at_revision`](Self::at_revision), with the Hub's listing at the
    /// commit ([`revision_listing`](Self::revision_listing)) fetched once
    /// through `cache` and read from there after.
    ///
    /// # Errors
    /// As [`at_revision`](Self::at_revision) and
    /// [`ResourceCache::hub_listing`], under a frame naming the revision.
    #[cfg(feature = "cache")]
    pub fn resolve_revision(
        &self,
        revision: &str,
        cache: &ResourceCache,
    ) -> BunsenResult<ResolvedBuild> {
        let listing = cache
            .hub_listing(&self.revision_listing(revision)?)
            .with_context(|| format!("{}@{revision}: the Hub's listing", self.name))?;
        self.at_revision(revision, Some(&listing))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::catalog::{
        BunsenCatalogStack,
        CatalogErrorExt,
    };

    const COMMIT_MAIN: &str = "1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a";
    const COMMIT_S1: &str = "2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b";
    const COMMIT_S2: &str = "3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c";
    const SHA_MAIN: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const SHA_S1: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const SHA_SHARED: &str = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";

    const PRELUDE: &str = r#"
$formats:
  safetensors: { $description: "A safetensors file.", $files: ["*.safetensors"] }
  safetensors-index: { $description: "A safetensors index.", $files: ["*.safetensors.index.json"] }
  json: { $description: "A JSON document.", $files: ["*.json"] }
$contracts:
  demo-lm:
    $kind: contract
    $description: "A demo LM."
    $resources:
      checkpoint: { $format: [safetensors] }
      config: { $format: [json] }
      tokenizer: { $format: [json] }
  demo-sharded-lm:
    $kind: contract
    $description: "A demo LM in shards."
    $resources:
      checkpoint: { $format: [safetensors-index] }
template_class_root: { $kind: template_class, $description: "The root." }
"#;

    /// A row with two other revisions, a checkpoint with a mirror, and a
    /// tokenizer from another repo.
    fn stack() -> BunsenCatalogStack {
        let mut stack = BunsenCatalogStack::new();
        stack.push_yaml("prelude", PRELUDE).unwrap();
        stack
            .push_yaml(
                "models",
                &format!(
                    r#"
demo:
  $kind: namespace
  $description: "Demo."
  m:
    $kind: build
    $description: "A model with checkpoints."
    $contract: demo-lm
    $resources: {{ checkpoint: checkpoint, config: config, tokenizer: tokenizer }}
    $revisions:
      $repo: org/m
      $at:
        s1: "{COMMIT_S1}"
        s2: "{COMMIT_S2}"
    checkpoint:
      $kind: resource
      $file: model.safetensors
      $format: safetensors
      $sha256: {SHA_MAIN}
      $size: 5
      $sources:
        - $base_url: https://mirror.example/m
        - $hub: {{ $repo: org/m, $revision: "{COMMIT_MAIN}" }}
    config:
      $kind: resource
      $file: config.json
      $format: json
      $sources:
        - $hub: {{ $repo: org/m, $revision: "{COMMIT_MAIN}" }}
    tokenizer:
      $kind: resource
      $file: tokenizer.json
      $format: json
      $sha256: {SHA_SHARED}
      $sources:
        - $hub: {{ $repo: org/base, $revision: "{COMMIT_MAIN}" }}
  sharded:
    $kind: build
    $description: "A sharded model with checkpoints."
    $contract: demo-sharded-lm
    $resources: {{ checkpoint: checkpoint }}
    $revisions:
      $repo: org/sharded
      $at:
        s1: "{COMMIT_S1}"
    checkpoint:
      $kind: resource
      $file: model.safetensors.index.json
      $format: safetensors-index
      $sources:
        - $hub: {{ $repo: org/sharded, $revision: "{COMMIT_MAIN}" }}
      $shards:
        - $file: model-00001-of-00002.safetensors
          $sha256: {SHA_MAIN}
          $size: 5
        - $file: model-00002-of-00002.safetensors
          $sha256: {SHA_SHARED}
          $size: 6
"#
                ),
            )
            .unwrap();
        stack
    }

    fn build() -> ResolvedBuild {
        let stack = stack();
        let name = stack.find_build("m").unwrap();
        stack.resolve_build(&name).unwrap()
    }

    fn listing() -> Vec<HubEntry> {
        serde_json::from_value(serde_json::json!([
            {"type": "file", "path": "config.json", "size": 3},
            {"type": "file", "path": "model.safetensors", "size": 134,
             "lfs": {"oid": SHA_S1, "size": 9}},
        ]))
        .unwrap()
    }

    #[test]
    fn test_split_revision() {
        assert_eq!(split_revision("a/b@s1"), ("a/b", Some("s1")));
        assert_eq!(split_revision("a/b"), ("a/b", None));
        assert!(is_revision_name("stage1-step0100000"));
        assert!(is_revision_name("v1.0_rc"));
        assert!(!is_revision_name("main"));
        assert!(!is_revision_name("a/b"));
        assert!(!is_revision_name(""));
    }

    /// The row keeps its table and is at no revision; its revisions are
    /// listed by name.
    #[test]
    fn test_the_row_holds_its_table() {
        let build = build();
        assert_eq!(build.revision, None);
        assert_eq!(build.revision_names(), ["s1", "s2"]);
        assert_eq!(build.revision_commit("s2").unwrap().1, COMMIT_S2);
        assert_eq!(build.resource_set().name, "demo/m");
    }

    /// The listing at the commit pins the LFS checkpoint; the mirror is
    /// dropped; the small config moves, unpinned, under a name of its own;
    /// another repo's tokenizer stays as it is.
    #[test]
    fn test_a_revision_pinned_by_the_listing() {
        let at = build().at_revision("s1", Some(&listing())).unwrap();
        assert_eq!(at.revision.as_deref(), Some("s1"));
        let set = at.resource_set();
        assert_eq!(set.name, "demo/m@s1");

        let checkpoint = set.get("checkpoint").unwrap();
        assert_eq!(checkpoint.sha256.as_deref(), Some(SHA_S1));
        assert_eq!(checkpoint.size, Some(9));
        assert_eq!(
            checkpoint.sources,
            vec![Source::Url(format!(
                "https://huggingface.co/org/m/resolve/{COMMIT_S1}/model.safetensors"
            ))],
            "the mirror's base URL serves the row's bytes, so it is dropped"
        );
        assert_eq!(checkpoint.name, "demo/m/checkpoint");

        let config = set.get("config").unwrap();
        assert_eq!(config.sha256, None);
        assert_eq!(config.name, "demo/m/config@s1");
        assert_eq!(
            config.sources,
            vec![Source::Url(format!(
                "https://huggingface.co/org/m/resolve/{COMMIT_S1}/config.json"
            ))]
        );

        let tokenizer = set.get("tokenizer").unwrap();
        assert_eq!(tokenizer.sha256.as_deref(), Some(SHA_SHARED));
        assert_eq!(tokenizer.name, "demo/m/tokenizer");
        assert_eq!(
            tokenizer.sources,
            vec![Source::Url(format!(
                "https://huggingface.co/org/base/resolve/{COMMIT_MAIN}/tokenizer.json"
            ))]
        );
    }

    /// With no listing, the moved files are unpinned, each under a name of
    /// its own; the listing is read from the commit.
    #[test]
    fn test_a_revision_without_a_listing() {
        let build = build();
        let at = build.at_revision("s2", None).unwrap();
        let checkpoint = at.resource_set().get("checkpoint").unwrap().clone();
        assert_eq!(checkpoint.sha256, None);
        assert_eq!(checkpoint.name, "demo/m/checkpoint@s2");
        let listing = build.revision_listing("s2").unwrap();
        assert_eq!(listing.name, "demo/m/listing");
        assert_eq!(listing.file, format!("org--m--{COMMIT_S2}.json"));
        assert_eq!(
            listing.sources,
            [Source::Url(format!(
                "https://huggingface.co/api/models/org/m/tree/{COMMIT_S2}"
            ))]
        );
    }

    /// A sharded row at a revision: with no listing, its shards unpinned,
    /// each cached under a name of its own (what a lookup of its presets
    /// needs); with the listing, every shard pinned; a listing without one
    /// of the row's shards refused.
    #[test]
    fn test_a_sharded_revision() {
        let stack = stack();
        let build = stack
            .resolve_build(&stack.find_build("sharded").unwrap())
            .unwrap();

        let unpinned = build.at_revision("s1", None).unwrap();
        let shards = &unpinned.resources["checkpoint"].entry.shards;
        assert!(
            shards
                .iter()
                .all(|s| s.sha256.is_none() && s.size.is_none())
        );
        let set = unpinned.resource_set();
        let shard = set.get("checkpoint.00001").unwrap();
        assert_eq!(shard.sha256, None);
        assert_eq!(shard.name, "demo/sharded/checkpoint@s1");

        let listing: Vec<HubEntry> = serde_json::from_value(serde_json::json!([
            {"type": "file", "path": "model.safetensors.index.json", "size": 40},
            {"type": "file", "path": "model-00001-of-00002.safetensors", "size": 134,
             "lfs": {"oid": SHA_S1, "size": 9}},
            {"type": "file", "path": "model-00002-of-00002.safetensors", "size": 134,
             "lfs": {"oid": SHA_SHARED, "size": 7}},
        ]))
        .unwrap();
        let pinned = build.at_revision("s1", Some(&listing)).unwrap();
        let shards = &pinned.resources["checkpoint"].entry.shards;
        assert_eq!(
            shards
                .iter()
                .map(|s| (s.sha256.as_deref(), s.size))
                .collect::<Vec<_>>(),
            [(Some(SHA_S1), Some(9)), (Some(SHA_SHARED), Some(7))]
        );
        assert_eq!(
            pinned.resource_set().get("checkpoint.00002").unwrap().name,
            "demo/sharded/checkpoint"
        );

        let err = build.at_revision("s1", Some(&listing[..2])).unwrap_err();
        assert!(
            err.to_string()
                .contains("does not pin the shard model-00002-of-00002.safetensors"),
            "{err}"
        );
    }

    #[test]
    fn test_an_unknown_revision() {
        let err = build().at_revision("s9", None).unwrap_err();
        assert!(
            err.to_string()
                .contains("has no revision `s9`; it has 2 (s1 .. s2)"),
            "{err}"
        );
    }

    /// A table naming `main`, a non-commit, or a repo no bound resource is
    /// had from is refused when its layer is pushed.
    #[test]
    fn test_a_bad_table_is_refused() {
        let mut stack = stack();
        let err = stack
            .push_yaml(
                "more",
                &format!(
                    r#"
demo:
  $kind: namespace
  $merge: update
  other:
    $kind: build
    $description: "A bad table."
    $contract: demo-lm
    $resources: {{ checkpoint: m/checkpoint, config: m/config, tokenizer: m/tokenizer }}
    $revisions:
      $repo: org/elsewhere
      $at:
        main: "{COMMIT_S1}"
        s3: "abc"
"#
                ),
            )
            .unwrap_err()
            .problem_lines();
        assert!(err.contains("`main` is not a revision name"), "{err}");
        assert!(err.contains("`abc` is not a commit"), "{err}");
        assert!(err.contains("moves `org/elsewhere`"), "{err}");
    }

    /// An occurrence that extends a build may not bring a table.
    #[test]
    fn test_an_extension_cannot_add_revisions() {
        let mut stack = stack();
        let err = stack
            .push_yaml(
                "more",
                &format!(
                    r#"
demo:
  $kind: namespace
  $merge: update
  m:
    $kind: build
    $merge: update
    $revisions: {{ $repo: org/m, $at: {{ s3: "{COMMIT_S1}" }} }}
"#
                ),
            )
            .unwrap_err();
        assert!(
            err.problem_lines()
                .contains("carries only its `$kind` and children"),
            "{err}"
        );
    }
}
