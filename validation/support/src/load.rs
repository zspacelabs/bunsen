//! A crate's fixtures, its checkpoints and a row's files, read and loaded.

use std::sync::Arc;

use bunsen::data::{
    builds::{
        BuildFactory,
        ConstructInit,
    },
    formats::LoadPolicy,
    resources::{
        LoadedResourceSet,
        ResourceCache,
        ResourceSet,
    },
};
use burn::tensor::Device;
use serde::de::DeserializeOwned;

use crate::weights_cache;

/// The committed fixture `{testdata}/{name}`, parsed from its JSON: a
/// family's fixture, `testdata` its directory
/// (`concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/lm_decoder/qwen3")`).
///
/// # Panics
/// When the file does not read or parse; the message names the path.
pub fn read_testdata<T: DeserializeOwned>(
    testdata: &str,
    name: &str,
) -> T {
    let path = format!("{testdata}/{name}");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {path}: {e}"))
}

/// `name`'s construct, through `factory` and [`weights_cache`], loaded on
/// `device` under `policy`.
///
/// # Panics
/// When it does not load; the message names `name`.
pub fn load_cached_construct<H: ConstructInit>(
    factory: &BuildFactory<H>,
    name: &str,
    device: &Device,
    policy: LoadPolicy,
) -> Arc<H::Construct> {
    factory
        .load_construct(name, &weights_cache(), device, policy)
        .unwrap_or_else(|e| panic!("load {name}: {e}"))
}

/// The resources of `set` under `keys`, those of them it has, as a set of
/// its name: a few of a row's files (its config, its tokenizer's) without
/// its weights.
pub fn resource_subset(
    set: &ResourceSet,
    keys: &[&str],
) -> ResourceSet {
    let mut subset = ResourceSet::new(set.name.clone());
    for key in keys {
        if let Some(resource) = set.get(key) {
            subset.insert(resource.clone());
        }
    }
    subset
}

/// The [`resource_subset`] of `set` under `keys`, fetched through `cache`
/// where it does not hold them: what a check reads of a row without
/// fetching its weights. A key `set` lacks is left out, so a check that
/// reads it finds no path ([`LoadedResourceSet::try_path`]).
///
/// # Panics
/// When the cache does not load them; the message names the set.
pub fn fetch_subset(
    cache: &ResourceCache,
    set: &ResourceSet,
    keys: &[&str],
) -> LoadedResourceSet {
    cache
        .load(&resource_subset(set, keys))
        .unwrap_or_else(|e| panic!("fetch {keys:?} of {}: {e}", set.name))
}

#[cfg(test)]
mod tests {
    use bunsen::data::{
        cache::BunsenDiskCacheOptions,
        resources::{
            Resource,
            ResourceCacheOptions,
        },
    };

    use super::*;

    /// A fixture reads from its directory, and a missing one names its path.
    #[test]
    fn test_read_testdata() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("testdata")).unwrap();
        std::fs::write(dir.path().join("testdata/a.json"), r#"{"x": [1, 2]}"#).unwrap();
        let testdata = dir.path().join("testdata");
        let testdata = testdata.to_str().unwrap();
        let read: std::collections::BTreeMap<String, Vec<i64>> = read_testdata(testdata, "a.json");
        assert_eq!(read["x"], [1, 2]);
        let missing =
            std::panic::catch_unwind(|| read_testdata::<i64>(testdata, "b.json")).unwrap_err();
        let message = missing.downcast_ref::<String>().unwrap();
        assert!(
            message.starts_with(&format!("read {testdata}/b.json")),
            "{message}"
        );
    }

    /// A row's files on disk, under `config` and `tokenizer`.
    fn row_files(dir: &std::path::Path) -> ResourceSet {
        let mut set = ResourceSet::new("row");
        for key in ["config", "tokenizer"] {
            let path = dir.join(format!("{key}.json"));
            std::fs::write(&path, key).unwrap();
            set.insert(Resource::given(key, path));
        }
        set
    }

    /// A subset keeps the set's name and the resources under the keys it
    /// has, and leaves out a key it lacks.
    #[test]
    fn test_resource_subset() {
        let dir = tempfile::tempdir().unwrap();
        let set = row_files(dir.path());
        let subset = resource_subset(&set, &["tokenizer", "chat_template"]);
        assert_eq!(subset.name, "row");
        assert_eq!(subset.keys(), ["tokenizer"]);
        assert_eq!(subset.get("tokenizer"), set.get("tokenizer"));
    }

    /// A fetched subset gives the paths of its keys alone.
    #[test]
    fn test_fetch_subset() {
        let dir = tempfile::tempdir().unwrap();
        let set = row_files(dir.path());
        let cache = ResourceCache::try_new(
            ResourceCacheOptions::default()
                .with_disk(
                    BunsenDiskCacheOptions::default()
                        .with_cache_dir(Some(dir.path().join("cache")))
                        .with_data_dir(Some(dir.path().join("data")))
                        .without_transfer_observers(),
                )
                .with_offline(true),
        )
        .unwrap();
        let loaded = fetch_subset(&cache, &set, &["config"]);
        assert_eq!(
            std::fs::read_to_string(loaded.try_path("config").unwrap()).unwrap(),
            "config"
        );
        assert!(loaded.try_path("tokenizer").is_err());
    }
}
