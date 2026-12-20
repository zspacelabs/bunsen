//! Test helpers for the YOLO kits' pretrained pathways: the audit every
//! kit's provider tests run.
//!
//! This module exists with the `testing` feature, and in bunsen's own unit
//! tests.

use alloc::{
    format,
    string::{
        String,
        ToString,
    },
    vec::Vec,
};

use super::UltralyticsYoloContract;
use crate::{
    data::{
        builds::{
            BuildFactory,
            CHECKPOINT,
            GEOMETRY,
        },
        catalog::resolve::ResolvedBuild,
    },
    kits::images::support::pretrained::ImageConstructConfig,
};

/// Asserts that `factory` lists `n_rows` rows, each `ultralytics/{name}`:
/// its resources exactly `resource_keys`, in order; a geometry it states
/// that reads as a `C`; and its checkpoint the release file of its name
/// (`{name}.pt`), a `PyTorch` pickle, pinned by its digest; its license
/// AGPL-3.0.
///
/// # Returns
/// The rows, by name, for the kit's own further checks (the labels a row
/// binds).
///
/// # Panics
/// When a row breaks any of that; the message names the row.
#[track_caller]
pub fn assert_ultralytics_rows<C: UltralyticsYoloContract>(
    factory: &BuildFactory<ImageConstructConfig<C>>,
    n_rows: usize,
    resource_keys: &[&str],
) -> Vec<(String, ResolvedBuild)> {
    let rows = factory.list();
    assert_eq!(rows.len(), n_rows, "{}'s rows", C::KIT);
    let mut named = Vec::new();
    for (_, row) in rows {
        let name = row.name.to_string();
        assert_eq!(row.name.segments()[0], "ultralytics", "{name}");
        let map = row.resource_set();
        map.try_validate()
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        assert_eq!(map.keys(), resource_keys, "{name}");
        let geometry = &row.args.get(GEOMETRY).expect("a stated geometry").value;
        serde_json::from_value::<C>(geometry.clone()).unwrap_or_else(|e| panic!("{name}: {e}"));
        let checkpoint = map.get(CHECKPOINT).unwrap();
        assert_eq!(checkpoint.file, format!("{}.pt", row.name.leaf()), "{name}");
        assert_eq!(checkpoint.format.as_deref(), Some("pytorch"), "{name}");
        assert!(checkpoint.sha256.is_some(), "{name}: pinned");
        assert_eq!(row.license.as_deref(), Some("agpl-3.0"), "{name}");
        named.push((name, row));
    }
    named
}
