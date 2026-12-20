//! A build catalog's builds of one contract, as a provider's builds.

use alloc::{
    format,
    string::String,
    vec::Vec,
};

#[cfg(feature = "cache")]
use crate::data::resources::ResourceCache;
use crate::{
    data::{
        builds::{
            BuildProvider,
            CATALOG,
        },
        catalog::{
            BunsenCatalogStack,
            CatalogName,
            CatalogRef,
            CatalogRule,
            ProcessCatalog,
            ResolvedBuild,
            builtin::find_spelling,
            catalog_error,
            revisions::split_revision,
        },
    },
    errors::BunsenResult,
};

/// The argument slot a contract states a geometry in
/// ([`BuildRef::stated`](super::BuildRef::stated)): for weights
/// that carry none (resnet's, and the `stated` variants of qwen3-asr's and
/// voxtral's), the geometry they are built in; for weights that carry their
/// own (whisper's), the one they must have.
pub const GEOMETRY: &str = "geometry";

/// A provider over the builds of one contract in a build catalog, each
/// named in full (`qwen/qwen3/qwen3-0.6b`).
///
/// A contract is what a kit's loader implements
/// ([`catalog_contracts`](crate::kits::support::pretrained::catalog_contracts)), so the
/// builds of a kit's contract, its variants' among them, are the ones its
/// loader can build. The builds are resolved once, when the provider is
/// made: a stack is not shared between threads, and a provider is.
///
/// A lookup takes a name as the catalog's lookups do: a build's full name,
/// or a shorter spelling whose segments are among its name's in order
/// (`qwen/qwen3-0.6b`, `qwen3-0.6b`), or one of its aliases'; a spelling two
/// builds match is ambiguous.
#[derive(Clone, Debug)]
pub struct CatalogBuildProvider {
    name: String,
    description: String,
    builds: Vec<ResolvedBuild>,
    /// The names a lookup tests, each with its build: the build's full name
    /// and each of its aliases'.
    names: Vec<(CatalogName, usize)>,
}

impl CatalogBuildProvider {
    /// The builds of `contract` (`qwen3-lm`; `qwen3-asr` for both of its
    /// variants) in `stack`, as the builds of a provider called `name`.
    ///
    /// # Errors
    /// A contract `$contracts` doesn't have, or a build that doesn't
    /// resolve.
    pub fn try_new(
        name: impl Into<String>,
        description: impl Into<String>,
        stack: &BunsenCatalogStack,
        contract: &str,
    ) -> BunsenResult<Self> {
        let contract_name = stack
            .try_contract(&CatalogRef::parse(contract)?)?
            .name()
            .clone();
        let mut builds = Vec::new();
        for build in stack.builds_of_contract(&contract_name) {
            builds.push(stack.resolve_build(&build)?);
        }
        Ok(Self::of_builds(name, description, builds))
    }

    fn of_builds(
        name: impl Into<String>,
        description: impl Into<String>,
        builds: Vec<ResolvedBuild>,
    ) -> Self {
        let mut names = Vec::new();
        for (index, build) in builds.iter().enumerate() {
            names.push((build.name.clone(), index));
            names.extend(build.aliases.iter().map(|a| (a.clone(), index)));
        }
        Self {
            name: name.into(),
            description: description.into(),
            builds,
            names,
        }
    }

    /// The builds, in the catalog's order.
    pub fn builds(&self) -> &[ResolvedBuild] {
        &self.builds
    }

    /// The build `name` names, if any.
    ///
    /// # Errors
    /// [`Absent`](crate::errors::BunsenErrorCategory::Absent) when two builds
    /// match it and neither is named in full.
    pub fn find(
        &self,
        name: &str,
    ) -> BunsenResult<Option<&ResolvedBuild>> {
        let found = find_spelling(&self.names, name, |i| self.builds[i].name.to_string())?;
        Ok(found.map(|i| &self.builds[i]))
    }
}

impl BuildProvider for CatalogBuildProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn list(&self) -> Vec<ResolvedBuild> {
        self.builds.clone()
    }

    /// The build `name` names, as [`find`](Self::find) does; `row@revision`
    /// is the row at one of its revisions
    /// ([`ResolvedBuild::at_revision`]), its moved files unpinned.
    fn lookup(
        &self,
        name: &str,
    ) -> BunsenResult<Option<ResolvedBuild>> {
        let (name, revision) = split_revision(name);
        let Some(build) = self.find(name)? else {
            return Ok(None);
        };
        match revision {
            None => Ok(Some(build.clone())),
            Some(revision) => build.at_revision(revision, None).map(Some),
        }
    }

    /// As [`lookup`](Self::lookup), with a revision's files pinned from the
    /// Hub's listing at its commit, fetched once into `cache`
    /// ([`ResolvedBuild::resolve_revision`]).
    #[cfg(feature = "cache")]
    fn resolve(
        &self,
        name: &str,
        cache: &ResourceCache,
    ) -> BunsenResult<Option<ResolvedBuild>> {
        let (name, revision) = split_revision(name);
        let Some(build) = self.find(name)? else {
            return Ok(None);
        };
        match revision {
            None => Ok(Some(build.clone())),
            Some(revision) => build.resolve_revision(revision, cache).map(Some),
        }
    }
}

impl ProcessCatalog {
    /// The process catalog's builds of `contract` (`qwen3-lm`; `qwen3-asr`
    /// for both of its variants), as the [`CATALOG`] provider's, described by
    /// the contract.
    ///
    /// # Errors
    /// [`Absent`](crate::errors::BunsenErrorCategory::Absent) for a contract
    /// `$contracts` doesn't have.
    pub fn provider(
        &self,
        contract: &str,
    ) -> BunsenResult<CatalogBuildProvider> {
        let contract_name = CatalogName::contracts_root().join(CatalogRef::parse(contract)?.path());
        let description = self.contract_description(&contract_name).ok_or_else(|| {
            catalog_error(
                CatalogRule::Lookup,
                format!("the process catalog has no contract `{contract}`"),
            )
        })?;
        let builds = self
            .builds()
            .iter()
            .filter(|build| {
                build
                    .contract
                    .as_ref()
                    .is_some_and(|c| c == &contract_name || c.is_within(&contract_name))
            })
            .cloned()
            .collect();
        Ok(CatalogBuildProvider::of_builds(
            CATALOG,
            description,
            builds,
        ))
    }

    /// [`provider`](Self::provider) of the process catalog, for a kit's
    /// default providers: the built-in layers are compiled in and tested
    /// whole, and an extension was imported when it was installed.
    ///
    /// # Panics
    /// When [`get`](Self::get) or [`provider`](Self::provider) fails, a bug
    /// in the built-in catalog.
    pub fn expect_provider(contract: &str) -> CatalogBuildProvider {
        Self::get()
            .and_then(|catalog| catalog.provider(contract))
            .unwrap_or_else(|e| panic!("the process catalog's `{contract}` builds: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::{
            catalog::{
                document::RevisionTable,
                testing::fixtures,
            },
            resources::Source,
        },
        errors::testing::ErrorMatcher,
        support::testing::expect_variant,
    };

    fn provider(contract: &str) -> CatalogBuildProvider {
        CatalogBuildProvider::try_new(
            "examples",
            "the example catalogs",
            &fixtures::example_stack().unwrap(),
            contract,
        )
        .unwrap()
    }

    /// A contract's builds are the provider's, named in full, with the
    /// catalog's implied tags.
    #[test]
    fn test_the_rows_are_the_contracts_builds() {
        let whisper = provider("whisper-asr");
        let names: Vec<String> = whisper
            .builds()
            .iter()
            .map(|b| b.name.to_string())
            .collect();
        assert!(
            names.iter().any(|n| n == "openai/whisper/large/large-v3"),
            "{names:?}"
        );
        assert!(names.iter().all(|n| n.starts_with("openai/whisper/")));
        let v3 = whisper.find("large-v3").unwrap().unwrap();
        assert_eq!(v3.tag("contract"), Some(&serde_json::json!("whisper-asr")));
        assert!(v3.presets.axis_of("translate").is_some());
    }

    /// A resource's sources: a place serves the file by its path, a URL
    /// names it, a local dir resolves from its templates.
    #[test]
    fn test_sources() {
        let whisper = provider("whisper-asr");
        let v1 = whisper.find("large-v1").unwrap().unwrap();
        let set = v1.resource_set();
        let checkpoint = set.get("checkpoint").unwrap();
        // Cached under the resource's full name.
        assert_eq!(checkpoint.name, "openai/whisper/large/large-v1/checkpoint");
        assert_eq!(checkpoint.dtype.as_deref(), Some("float16"));
        assert!(
            matches!(&checkpoint.sources[0], Source::LocalDir { name, .. } if name == "openai-whisper")
        );
        expect_variant!(let Source::Url(url) = &checkpoint.sources[1]);
        assert!(url.ends_with("/large-v1.pt"), "{url}");
        assert!(set.get("vocabulary").is_some());
    }

    /// Lookups take the shorter spellings the catalog's do; a name no row
    /// has is "not here"; one two rows match is ambiguous (the built-in
    /// catalog's two `resnet34`s).
    #[test]
    fn test_lookups() {
        let whisper = provider("whisper-asr");
        for name in [
            "openai/whisper/large/large-v3",
            "openai/large-v3",
            "large-v3",
            "LARGE-V3",
        ] {
            assert_eq!(
                whisper.lookup(name).unwrap().unwrap().name.to_string(),
                "openai/whisper/large/large-v3",
                "{name}"
            );
        }
        assert!(whisper.lookup("qwen3-0.6b").unwrap().is_none());
        assert!(whisper.lookup("large").unwrap().is_none(), "a namespace");

        // The resnet builds are in the built-in catalog's `kits` layer.
        if !cfg!(feature = "kits") {
            return;
        }

        let resnet = ProcessCatalog::get()
            .unwrap()
            .provider("resnet-classifier")
            .unwrap();
        ErrorMatcher::absent()
            .message_contains("`resnet34` is ambiguous: torchvision/resnet34, timm/resnet34")
            .assert_err(&resnet.lookup("resnet34"));
        assert_eq!(
            resnet
                .lookup("timm/resnet34")
                .unwrap()
                .unwrap()
                .name
                .to_string(),
            "timm/resnet34.bt_in1k",
            "an alias resolves to the build it names"
        );
    }

    const COMMIT_S1: &str = "2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b";

    /// The example `qwen3-0.6b`, given a revision `s1` of its repo.
    fn qwen_with_revisions(hub_origins: Vec<String>) -> CatalogBuildProvider {
        let mut build = provider("qwen3-lm")
            .find("qwen3-0.6b")
            .unwrap()
            .unwrap()
            .clone();
        build.revisions = Some(RevisionTable {
            repo: "Qwen/Qwen3-0.6B".into(),
            at: [("s1".to_string(), COMMIT_S1.to_string())].into(),
        });
        build.hub_origins = hub_origins;
        CatalogBuildProvider::of_builds("examples", "a row with revisions", vec![build])
    }

    /// `row@revision` is the row at the revision, its moved files unpinned
    /// until a cache pins them; its id carries the revision; an unknown
    /// revision is refused, an unknown row is "not here".
    #[test]
    fn test_a_revision_lookup() {
        let qwen = qwen_with_revisions(Vec::new());
        let at = qwen.lookup("qwen3-0.6b@s1").unwrap().unwrap();
        assert_eq!(at.revision.as_deref(), Some("s1"));
        assert_eq!(qwen.id(&at), "examples:qwen/qwen3/qwen3-0.6b@s1");
        let set = at.resource_set();
        let checkpoint = set.get("checkpoint").unwrap();
        assert_eq!(checkpoint.sha256, None);
        assert_eq!(
            checkpoint.sources,
            [Source::Url(format!(
                "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/{COMMIT_S1}/model.safetensors"
            ))]
        );
        assert_eq!(
            at.presets,
            qwen.find("qwen3-0.6b").unwrap().unwrap().presets,
            "a revision is the row's presets"
        );

        ErrorMatcher::absent()
            .message_contains("has no revision `s9`; it has 1 (s1 .. s1)")
            .assert_err(&qwen.lookup("qwen3-0.6b@s9"));
        assert!(qwen.lookup("qwen3-8b@s1").unwrap().is_none());
    }

    /// Through a cache, against a loopback hub: the listing at the commit
    /// is fetched once and pins the checkpoint; an offline cache resolves
    /// the revision again from the cached listing.
    #[cfg(feature = "fetch")]
    #[test]
    fn test_a_revision_resolves_through_the_cache() {
        use crate::data::{
            cache::{
                BunsenDiskCacheOptions,
                testing::serve_once,
            },
            resources::ResourceCacheOptions,
        };

        const SHA_S1: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

        let listing = format!(
            r#"[
              {{"type":"file","size":1983,"path":"config.json"}},
              {{"type":"file","size":135,"path":"model.safetensors",
                "lfs":{{"oid":"{SHA_S1}","size":3}}}}
            ]"#
        );
        let listing: &'static [u8] = listing.into_bytes().leak();
        let dir = tempfile::tempdir().unwrap();
        let cache_at = |offline: bool| {
            ResourceCache::try_new(
                ResourceCacheOptions::default()
                    .with_disk(
                        BunsenDiskCacheOptions::default()
                            .with_cache_dir(Some(dir.path().join("cache")))
                            .without_transfer_observers(),
                    )
                    .with_offline(offline),
            )
            .unwrap()
        };
        // The server answers one request, whatever the path: the listing.
        let origin = serve_once("any", listing)
            .rsplit_once('/')
            .unwrap()
            .0
            .to_string();
        let qwen = qwen_with_revisions(vec![origin.clone()]);

        let at = qwen
            .resolve("qwen3-0.6b@s1", &cache_at(false))
            .unwrap()
            .unwrap();
        let set = at.resource_set();
        let checkpoint = set.get("checkpoint").unwrap();
        assert_eq!(checkpoint.sha256.as_deref(), Some(SHA_S1));
        assert_eq!(checkpoint.size, Some(3));
        assert_eq!(
            checkpoint.sources,
            [Source::Url(format!(
                "{origin}/Qwen/Qwen3-0.6B/resolve/{COMMIT_S1}/model.safetensors"
            ))]
        );
        let config = set.get("config").unwrap();
        assert_eq!(config.sha256, None, "a small file is not pinned");
        assert_eq!(config.name, "qwen/qwen3/qwen3-0.6b/config@s1");

        // The server took its one request; the listing is cached.
        let again = qwen
            .resolve("qwen3-0.6b@s1", &cache_at(true))
            .unwrap()
            .unwrap();
        assert_eq!(again, at);
    }
}
