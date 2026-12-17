//! A crate's committed fixtures and its checkpoints, read and loaded.

use std::sync::Arc;

use bunsen::data::{
    builds::{
        BuildFactory,
        ConstructInit,
    },
    formats::LoadPolicy,
};
use burn::tensor::Device;
use serde::de::DeserializeOwned;

use crate::weights_cache;

/// The committed fixture `testdata/{name}` of the crate at `manifest_dir`
/// (its `env!("CARGO_MANIFEST_DIR")`), parsed from its JSON.
///
/// # Panics
/// When the file does not read or parse; the message names the path.
pub fn read_testdata<T: DeserializeOwned>(
    manifest_dir: &str,
    name: &str,
) -> T {
    let path = format!("{manifest_dir}/testdata/{name}");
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixture reads from the crate's `testdata/`, and a missing one names
    /// its path.
    #[test]
    fn test_read_testdata() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("testdata")).unwrap();
        std::fs::write(dir.path().join("testdata/a.json"), r#"{"x": [1, 2]}"#).unwrap();
        let manifest_dir = dir.path().to_str().unwrap();
        let read: std::collections::BTreeMap<String, Vec<i64>> =
            read_testdata(manifest_dir, "a.json");
        assert_eq!(read["x"], [1, 2]);
        let missing =
            std::panic::catch_unwind(|| read_testdata::<i64>(manifest_dir, "b.json")).unwrap_err();
        let message = missing.downcast_ref::<String>().unwrap();
        assert!(
            message.starts_with(&format!("read {manifest_dir}/testdata/b.json")),
            "{message}"
        );
    }
}
