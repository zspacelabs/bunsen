//! # What the validation crates share
//!
//! [`weights_cache`], the cache every validation crate loads its checkpoints
//! through. A crate re-exports it, so its tests and helpers call it as their
//! own. [`config_key`], the key of a config's derived fixtures (an eval
//! transform's preprocessed inputs).

use bunsen::data::resources::{
    ResourceCache,
    ResourceCacheOptions,
};

/// The weights cache the tests load the checkpoints through: bunsen's own
/// (`BUNSEN_CACHE_DIR`, or the user's cache directory), which fetches a
/// pinned file the first time it is asked for; offline when
/// `BUNSEN_VALIDATE_OFFLINE` is set. Routing the checkpoints through the
/// library's own factory is also what the validation crates validate.
///
/// # Panics
/// When the cache does not open.
pub fn weights_cache() -> ResourceCache {
    let offline = std::env::var_os("BUNSEN_VALIDATE_OFFLINE").is_some();
    ResourceCache::try_new(ResourceCacheOptions::default().with_offline(offline))
        .expect("open the resource cache")
}

/// The key of what a fixture derives from `config` (an eval transform's
/// preprocessed inputs, say): the first 16 hex digits of the SHA-256 of its
/// JSON, its unset (`null`) fields left out.
///
/// Leaving them out keeps a key when a config gains an optional field: a
/// config that does not set it serializes as it did before the field
/// existed, so its committed fixtures still name it.
///
/// # Panics
/// When `config` does not serialize to a JSON object.
pub fn config_key<T: serde::Serialize>(config: &T) -> String {
    use sha2::{
        Digest,
        Sha256,
    };
    let json = without_null_fields(
        &serde_json::to_string(config).expect("a config serializes"),
        &serde_json::to_value(config).expect("a config serializes"),
    );
    Sha256::digest(json.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>()[..16]
        .to_string()
}

/// `json`, an object serialized in its fields' order, with each top-level
/// field `value` holds as `null` removed, the order of the rest kept.
fn without_null_fields(
    json: &str,
    value: &serde_json::Value,
) -> String {
    let object = value.as_object().expect("a config is a JSON object");
    let mut json = json.to_string();
    for (key, field) in object {
        if !field.is_null() {
            continue;
        }
        let entry = format!("{}:null", serde_json::Value::String(key.clone()));
        json = json
            .replace(&format!(",{entry}"), "")
            .replace(&format!("{entry},"), "")
            .replace(&entry, "");
    }
    json
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(serde::Serialize)]
    struct Before {
        size: [usize; 2],
        mean: Vec<f32>,
    }

    #[derive(serde::Serialize)]
    struct After {
        size: [usize; 2],
        pad: Option<usize>,
        mean: Vec<f32>,
        fill: Option<Vec<f32>>,
    }

    /// A config whose new optional fields are unset keys as it did before
    /// them; set, they change the key.
    #[test]
    fn test_config_key_leaves_out_unset_fields() {
        let before = Before {
            size: [224, 224],
            mean: vec![0.5],
        };
        let after = |pad, fill| After {
            size: [224, 224],
            pad,
            mean: vec![0.5],
            fill,
        };
        assert_eq!(config_key(&after(None, None)), config_key(&before));
        assert_ne!(config_key(&after(Some(32), None)), config_key(&before));
        assert_ne!(
            config_key(&after(None, Some(vec![0.4]))),
            config_key(&before)
        );
        assert_eq!(config_key(&before).len(), 16);
    }
}
