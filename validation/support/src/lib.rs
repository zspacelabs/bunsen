//! # What the validation crates share
//!
//! [`weights_cache`], the cache every validation crate loads its checkpoints
//! through. A crate re-exports it, so its tests and helpers call it as their
//! own. [`read_testdata`], a crate's committed fixture;
//! [`load_cached_construct`], a checkpoint through a kit's factory and the
//! weights cache; [`fetch_subset`], a few of a row's files (its
//! [`resource_subset`]) without its weights. [`config_key`], the key of a
//! config's derived fixtures (an eval transform's preprocessed inputs).
//!
//! [`segment`], a row's name in a test path and an image row's fixture
//! name, as `cargo validate` selects the row's tests by it. [`row_tests!`],
//! a crate's row list and the tests of its rows, written from one list of
//! `test => "row"` pairs; [`concat_rows`], one list over several.
//! [`argmax`], an LM's greedy token; [`top1`], a classifier's top classes.
//!
//! `lm` (feature `lm`), what the LM crates share of their greedy decode
//! and header checks: the greedy and encode records, the near-tie margins
//! and the bf16 tolerance, a decode held to its record, bunsen's decodes
//! through a model's decode state or a flat KV cache, and a row's
//! checkpoint held to its kit's model from its shards' headers.
//!
//! `chat` (feature `chat`, which takes `lm`), what the LM crates share of
//! their chat checks: a chat fixture's conversations, renders and sessions,
//! and `bunsen_tool::language::chat`'s sessions held to the reference's
//! greedy chat replies.
//!
//! `photos` (feature `photos`), what the image crates share of their
//! fixtures: the safetensors reader, the committed photos and what a fixture
//! states of each, the reference's inputs, the fixture plan, bunsen's own
//! preprocessing of a photo, and a check's values compared under a named
//! tolerance.
//!
//! What bunsen has, the crates take from it: a tensor's values on the host
//! from `bunsen::support::testing::tensor_to_vec_as`, the SHA-256 of a
//! fixture's bytes from [`bunsen_fetch::sha256_of_bytes`], the KV cache
//! storages a decode runs through from
//! `bunsen::ops::transformers::attention::testing::KV_CACHE_STORAGES` (both
//! under bunsen's `testing` feature).

#[cfg(feature = "chat")]
pub mod chat;
#[cfg(feature = "lm")]
pub mod lm;
mod load;
mod logits;
#[cfg(feature = "photos")]
pub mod photos;
mod rows;

use bunsen::data::resources::{
    ResourceCache,
    ResourceCacheOptions,
};
use bunsen_fetch::sha256_of_bytes;
pub use load::*;
pub use logits::*;
pub use rows::*;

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
    let json = without_null_fields(
        &serde_json::to_string(config).expect("a config serializes"),
        &serde_json::to_value(config).expect("a config serializes"),
    );
    sha256_of_bytes(json.as_bytes())[..16].to_string()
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
    use bunsen::support::testing::{
        cpu_device,
        tensor_to_vec_as,
    };
    use burn::{
        Tensor,
        tensor::{
            DType,
            TensorData,
        },
    };

    use super::*;

    /// A half-float tensor read with `tensor_to_vec_as::<f32, _>` is the read
    /// of its cast to f32 on the device: both widen exactly, the one on the
    /// host, the other on the device.
    #[test]
    fn test_tensor_to_vec_as_reads_half_floats_as_a_device_cast() {
        let device = cpu_device();
        let values: Vec<f32> = (-60..60)
            .flat_map(|e| [1.0f32, -1.37, 1.9921875].map(|m| m * 2f32.powi(e / 4)))
            .chain([0.0, -0.0, 65504.0, 6.0e-8, 1.0e5])
            .collect();
        let n = values.len();
        let f32s = Tensor::<1>::from_data(TensorData::new(values, [n]), &device);
        for dtype in [DType::F16, DType::BF16] {
            let half = f32s.clone().cast(dtype);
            let host: Vec<u32> = tensor_to_vec_as::<f32, _>(&half)
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let device_cast: Vec<u32> = half
                .cast(DType::F32)
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(host, device_cast, "{dtype:?}");
        }
    }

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
        // The first 16 hex digits of the SHA-256 of
        // `{"size":[224,224],"mean":[0.5]}`.
        assert_eq!(config_key(&before), "10b6ab9b82b4b1ae");
    }
}
