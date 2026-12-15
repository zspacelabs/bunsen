//! Audits of a kit's factory and its pinned rows.

use alloc::{
    string::{
        String,
        ToString,
    },
    vec::Vec,
};

use crate::data::{
    builds::{
        BuildFactory,
        CHECKPOINT,
        ConstructInit,
    },
    catalog::resolve::ResolvedBuild,
};

/// Asserts that `factory` serves `C`'s kit through the built-in catalog
/// alone.
///
/// # Panics
/// When it doesn't.
#[track_caller]
pub fn assert_catalog_provider<C: ConstructInit>(factory: &BuildFactory<C>) {
    assert_eq!(factory.kit(), C::KIT);
    let names: Vec<&str> = factory.providers().iter().map(|p| p.name()).collect();
    assert_eq!(names, ["catalog"], "{}'s providers", C::KIT);
}

/// Asserts that every row `factory` lists validates, has a checkpoint (one
/// file or a shard index) and each of `keys`, and that every resource in it
/// is pinned to one URL, which contains `url_part` when given.
///
/// # Returns
/// The rows, by name, for the kit's own further checks.
///
/// # Panics
/// When a row breaks any of that; the message names the row and the slot.
#[track_caller]
pub fn assert_rows_pinned<C: ConstructInit>(
    factory: &BuildFactory<C>,
    keys: &[&str],
    url_part: Option<&str>,
) -> Vec<(String, ResolvedBuild)> {
    let mut rows = Vec::new();
    for (_, row) in factory.list() {
        let name = row.name.to_string();
        let map = row.resource_set();
        map.try_validate()
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        map.try_get_checkpoint(CHECKPOINT)
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        for key in keys {
            assert!(map.get(key).is_some(), "{name}: {key}");
        }
        for resource in map.resources.values() {
            assert!(resource.is_pinned(), "{name}: {} is pinned", resource.slot);
            let urls = resource.urls();
            assert_eq!(urls.len(), 1, "{name}: {}'s one URL", resource.slot);
            if let Some(part) = url_part {
                assert!(urls[0].contains(part), "{name}: {}", urls[0]);
            }
        }
        rows.push((name, row));
    }
    rows
}

/// Asserts that the kit `K`'s toy `name` under `dir` (`{name}.config.json`
/// and `{name}.safetensors`), checked from its header alone
/// ([`check_header`](super::check_header)), loads every parameter of the
/// model the kit's loader builds of it, and that the loader loads it too;
/// through a cache in a temporary directory, on the CPU.
///
/// # Returns
/// What the check found: every parameter applied, and the tensors left
/// unused, for the kit's own further checks.
///
/// # Panics
/// When the check or the load fails, or the check applies other than every
/// parameter.
#[cfg(feature = "cache")]
#[track_caller]
pub fn assert_toy_header_checks<K: super::TransformersLmKit>(
    dir: &std::path::Path,
    name: &str,
) -> crate::data::formats::NamedTensorsApplied {
    use crate::{
        burner::module::module_param_shapes,
        data::{
            builds::CONFIG,
            cache::BunsenDiskCacheOptions,
            formats::LoadPolicy,
            resources::{
                Resource,
                ResourceCache,
                ResourceCacheOptions,
                ResourceSet,
            },
        },
        support::testing::cpu_device,
    };

    let temp = tempfile::tempdir().unwrap();
    let cache = ResourceCache::new(
        ResourceCacheOptions::default().with_disk(
            BunsenDiskCacheOptions::default()
                .with_cache_dir(Some(temp.path().join("cache")))
                .without_transfer_observers(),
        ),
    )
    .unwrap();
    let mut checkpoint = Resource::given(K::CHECKPOINT, dir.join(format!("{name}.safetensors")));
    checkpoint.format = Some(crate::data::resources::SAFETENSORS.to_string());
    let map = ResourceSet::new(name)
        .with_resource(Resource::given(
            CONFIG,
            dir.join(format!("{name}.config.json")),
        ))
        .with_resource(checkpoint);
    let device = cpu_device();

    let mut checked = super::check_header::<K>(&map, &cache, &device)
        .unwrap_or_else(|e| panic!("{name}'s header check: {e:#}"));
    let loaded = cache.load(&map).unwrap();
    let (config, _) = super::read_config::<K>(&loaded).unwrap();
    let model = K::load(&loaded, &config, &device, LoadPolicy::performance())
        .unwrap_or_else(|e| panic!("{name}'s load: {e:#}"));
    let mut params: Vec<String> = module_param_shapes(&model)
        .into_iter()
        .map(|p| p.path)
        .collect();
    params.sort();
    checked.applied.sort();
    assert_eq!(
        checked.applied, params,
        "{name}: the check applies every parameter"
    );
    checked
}
