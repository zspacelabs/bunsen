//! # Segmentation model validation
//!
//! bunsen's semantic segmenters against the `ultralytics` package: the
//! `yolo-sem` kit's rows (`ultralytics/yolo26n-sem` …), parameterised by
//! catalog row. Their fixtures come from
//! `validation/tools/agpl/gen_ultralytics_sem_fixtures.py` (AGPL-3.0).
//!
//! The images are the workspace's committed CC0 photos
//! ([`bunsen_test_images::ALL`]). The rows are trained on street scenes
//! (Cityscapes); the bus is one, the rest are not, and every photo gets a
//! class map all the same. What is committed is what the reference computes
//! from them, per row, in `testdata/<segment>.safetensors` ([`RowFixture`]).
//! The reference's preprocessed inputs are pixels, and stay in the local
//! cache ([`inputs_path`]).
//!
//! ## Making the fixtures
//!
//! A fresh checkout runs two steps before the checks can run:
//!
//! 1. `cargo run -p segmentation-model-validation --features checkpoints --bin
//!    segmentation-fixture-plan > plan.json`: resolves each row through bunsen,
//!    fetches its release file into the cache, and writes the plan: each row's
//!    checkpoint path, eval transform, and where its inputs and fixture go, and
//!    the photos.
//! 2. `python -I validation/tools/agpl/gen_ultralytics_sem_fixtures.py
//!    plan.json`, in the `ultralytics` venv: the package reads the same files,
//!    writes the preprocessed inputs into the cache and each row's fixture into
//!    `testdata/`.
//!
//! Step 2 rewrites every committed fixture it covers (`git diff` shows which
//! changed); on another machine it only fills the cache.
//!
//! ## The checks
//!
//! Per row (`models::<segment>`), per photo, on the reference's
//! preprocessed input (its digest the fixture's): bunsen's class logits, as
//! each class's mean and mean absolute value over the map; and its class
//! map, through the driver, against the reference's at every pixel but its
//! near ties. bunsen's own preprocessing of the same photo is held to the
//! reference's input: the same size, and the pixels at a tolerance, so a
//! decoder difference never hides in the model check.

use std::path::{
    Path,
    PathBuf,
};

use bunsen::kits::images::support::transform::ImageEvalTransformConfig;
use bunsen_test_images::ImageFixture;
use sha2::{
    Digest,
    Sha256,
};

/// The rows with committed fixtures, by bunsen's row name.
pub const ROWS: &[&str] = &[
    "ultralytics/yolo26n-sem",
    "ultralytics/yolo26s-sem",
    "ultralytics/yolo26m-sem",
    "ultralytics/yolo26l-sem",
    "ultralytics/yolo26x-sem",
];

/// The photos every fixture covers: the workspace's committed ones.
pub const PHOTOS: [ImageFixture; 6] = bunsen_test_images::ALL;

/// A photo's name in a fixture: its file's stem (`golden_retriever`).
pub fn photo_stem(photo: &ImageFixture) -> &'static str {
    photo.file.split('.').next().unwrap_or(photo.file)
}

/// A row's segment in a test path and its fixture's name: its last `/`
/// part, `-` and `.` as `_` and a revision's `@` as `__`, as `cargo validate`
/// maps a model id.
pub fn segment(row: &str) -> String {
    row.rsplit('/')
        .next()
        .unwrap_or(row)
        .replace('@', "__")
        .replace(['-', '.'], "_")
}

/// A row's committed fixture.
pub fn fixture_path(row: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join(format!("{}.safetensors", segment(row)))
}

/// The key of an eval transform's preprocessed inputs: the first 16 hex
/// digits of the SHA-256 of its JSON, its unset fields left out
/// ([`config_key`](validation_support::config_key)). Rows of one transform
/// share inputs.
pub fn input_key(transform: &ImageEvalTransformConfig) -> String {
    validation_support::config_key(transform)
}

/// Lowercase hex.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Where the preprocessed inputs of `key` are kept, in the cache's data
/// directory: local, never committed.
pub fn inputs_path(
    cache: &bunsen::data::resources::ResourceCache,
    key: &str,
) -> PathBuf {
    cache.disk().data_path(
        &["validation", "segmentation"],
        format!("inputs-{key}.safetensors"),
    )
}

/// One photo's part of a row's fixture: the reference's answers on it.
#[derive(Debug, Clone)]
pub struct PhotoFixture {
    /// The photo's name ([`photo_stem`]).
    pub stem: String,
    /// The photo's `[height, width]`, as the reference read it.
    pub source_hw: [usize; 2],
    /// The reference's input's `[height, width]`.
    pub input_hw: [usize; 2],
    /// The reference's logit map's `[height, width]`.
    pub logits_hw: [usize; 2],
    /// The SHA-256 of the reference's input's float32 bytes.
    pub input_sha256: String,
    /// Each class's logit mean over the map.
    pub logit_mean: Vec<f32>,
    /// Each class's logit mean absolute value over the map.
    pub logit_mean_abs: Vec<f32>,
    /// The class map at the photo's size, row-major.
    pub class_map: Vec<u8>,
    /// The near ties: the pixels (row-major indices) whose best logit leads
    /// its runner-up by less than the fixture's `tie`.
    pub near_ties: Vec<usize>,
}

/// A row's committed fixture: the release file's facts and each photo's
/// answers.
#[derive(Debug, Clone)]
pub struct RowFixture {
    /// The key of the inputs the answers are of.
    pub input_key: String,
    /// The release file's class names, in class order.
    pub names: Vec<String>,
    /// Its batch norms' epsilons.
    pub norm_eps: Vec<f64>,
    /// The predictor's arguments.
    pub predictor: PredictorArgs,
    /// The logit lead under which a pixel is a near tie.
    pub tie: f32,
    /// Each photo's answers, in [`PHOTOS`]' order.
    pub photos: Vec<PhotoFixture>,
}

/// The reference predictor's arguments a fixture records.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct PredictorArgs {
    /// Its image size.
    pub imgsz: usize,
    /// Whether it pads only to a stride multiple.
    pub rect: bool,
}

/// A float32 tensor of a safetensors file, and its shape.
fn f32_tensor(
    file: &safetensors::SafeTensors<'_>,
    name: &str,
    path: &Path,
) -> (Vec<f32>, Vec<usize>) {
    let view = file
        .tensor(name)
        .unwrap_or_else(|e| panic!("{}: {name}: {e}", path.display()));
    assert_eq!(
        view.dtype(),
        safetensors::Dtype::F32,
        "{}: {name}",
        path.display()
    );
    let values = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    (values, view.shape().to_vec())
}

/// A tensor of a safetensors file, of `dtype`, its raw bytes (borrowed from
/// the file's buffer).
fn raw_tensor<'data>(
    file: &safetensors::SafeTensors<'data>,
    name: &str,
    dtype: safetensors::Dtype,
    path: &Path,
) -> &'data [u8] {
    let view = file
        .tensor(name)
        .unwrap_or_else(|e| panic!("{}: {name}: {e}", path.display()));
    assert_eq!(view.dtype(), dtype, "{}: {name}", path.display());
    view.data()
}

/// A run-length encoded class map: each run's class (`classes`) and length
/// (`lengths`, int32), decoded to `pixels` classes.
fn decode_runs(
    classes: &[u8],
    lengths: &[u8],
    pixels: usize,
    what: &str,
) -> Vec<u8> {
    let lengths = lengths.as_chunks::<4>().0;
    assert_eq!(classes.len(), lengths.len(), "{what}: runs");
    let mut map = Vec::with_capacity(pixels);
    for (&class, length) in classes.iter().zip(lengths) {
        let length = usize::try_from(i32::from_le_bytes(*length)).expect("a run length");
        map.extend(std::iter::repeat_n(class, length));
    }
    assert_eq!(map.len(), pixels, "{what}: the runs cover the map");
    map
}

/// A safetensors file's `__metadata__` entry `key`, parsed as JSON.
fn metadata<T: serde::de::DeserializeOwned>(
    bytes: &[u8],
    key: &str,
    path: &Path,
) -> T {
    let (_, header) = safetensors::SafeTensors::read_metadata(bytes)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let value = header
        .metadata()
        .as_ref()
        .and_then(|m| m.get(key).cloned())
        .unwrap_or_else(|| panic!("{}: no metadata {key}", path.display()));
    serde_json::from_str(&value)
        .or_else(|_| serde_json::from_value(serde_json::Value::String(value)))
        .unwrap_or_else(|e| panic!("{}: {key}: {e}", path.display()))
}

/// What the fixture's `photos` metadata says of one photo.
#[derive(serde::Deserialize)]
struct PhotoMeta {
    stem: String,
    sha256: String,
    source_hw: [usize; 2],
}

/// Reads a row's committed fixture.
///
/// # Panics
/// When it is missing or malformed, or its photos are not [`PHOTOS`].
pub fn read_fixture(row: &str) -> RowFixture {
    use std::collections::BTreeMap;

    let path = fixture_path(row);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let file = safetensors::SafeTensors::deserialize(&bytes)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let stated: String = metadata(&bytes, "row", &path);
    assert_eq!(stated, row, "{}", path.display());
    let shas: BTreeMap<String, String> = metadata(&bytes, "input_sha256", &path);
    let input_hw: BTreeMap<String, [usize; 2]> = metadata(&bytes, "input_hw", &path);
    let logits_hw: BTreeMap<String, [usize; 2]> = metadata(&bytes, "logits_hw", &path);
    let metas: Vec<PhotoMeta> = metadata(&bytes, "photos", &path);
    assert_eq!(metas.len(), PHOTOS.len(), "{}: photos", path.display());
    let photos = metas
        .into_iter()
        .zip(PHOTOS)
        .map(|(meta, photo)| {
            assert_eq!(meta.stem, photo_stem(&photo), "{}", path.display());
            assert_eq!(
                meta.sha256,
                photo.sha256,
                "{}: {}",
                path.display(),
                meta.stem
            );
            let s = &meta.stem;
            let [h, w] = meta.source_hw;
            let class_map = decode_runs(
                raw_tensor(
                    &file,
                    &format!("class_runs_{s}"),
                    safetensors::Dtype::U8,
                    &path,
                ),
                raw_tensor(
                    &file,
                    &format!("run_lengths_{s}"),
                    safetensors::Dtype::I32,
                    &path,
                ),
                h * w,
                &format!("{} {s}", path.display()),
            );
            let near_ties = raw_tensor(
                &file,
                &format!("near_ties_{s}"),
                safetensors::Dtype::I64,
                &path,
            )
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| usize::try_from(i64::from_le_bytes(*b)).expect("an index"))
            .collect();
            PhotoFixture {
                stem: s.clone(),
                source_hw: meta.source_hw,
                input_hw: input_hw[s],
                logits_hw: logits_hw[s],
                input_sha256: shas[s].clone(),
                logit_mean: f32_tensor(&file, &format!("logit_mean_{s}"), &path).0,
                logit_mean_abs: f32_tensor(&file, &format!("logit_mean_abs_{s}"), &path).0,
                class_map,
                near_ties,
            }
        })
        .collect();
    RowFixture {
        input_key: metadata(&bytes, "input_key", &path),
        names: metadata(&bytes, "names", &path),
        norm_eps: metadata(&bytes, "norm_eps", &path),
        predictor: metadata(&bytes, "predictor", &path),
        tie: metadata(&bytes, "tie", &path),
        photos,
    }
}

/// The reference's preprocessed inputs of every photo: per photo, its
/// `[1, 3, h, w]` values, shape, and the SHA-256 of its float32 bytes.
pub type PhotoInputs = Vec<(Vec<f32>, [usize; 4], String)>;

/// Reads the reference's preprocessed inputs of [`PHOTOS`] from `path`.
///
/// # Panics
/// When the file is missing (with how to make it) or malformed.
pub fn read_inputs(path: &Path) -> PhotoInputs {
    let bytes = std::fs::read(path).unwrap_or_else(|e| {
        panic!(
            "{}: {e}: the preprocessed inputs are made locally: run \
             `segmentation-fixture-plan`, then \
             `validation/tools/agpl/gen_ultralytics_sem_fixtures.py` (the crate's docs)",
            path.display()
        )
    });
    let file = safetensors::SafeTensors::deserialize(&bytes)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    PHOTOS
        .iter()
        .map(|photo| {
            let name = format!("input_{}", photo_stem(photo));
            let view = file
                .tensor(&name)
                .unwrap_or_else(|e| panic!("{}: {name}: {e}", path.display()));
            let shape: [usize; 4] = view.shape().try_into().expect("a 4D input");
            let sha = hex(&Sha256::digest(view.data()));
            let (values, _) = f32_tensor(&file, &name, path);
            (values, shape, sha)
        })
        .collect()
}

pub use validation_support::weights_cache;

/// `row`'s build, resolved through the semantic segmentation kit's factory.
#[cfg(feature = "checkpoints")]
pub fn resolve_row(
    row: &str,
    cache: &bunsen::data::resources::ResourceCache,
) -> bunsen::data::builds::BuildRef {
    bunsen::kits::images::segmentation::yolo::pretrained::default_yolo_sem_factory()
        .expect("the yolo semantic segmenter factory")
        .resolve(row, cache)
        .unwrap_or_else(|e| panic!("resolve {row}: {e:#}"))
        .model
}

/// `row`'s model, its weights loaded under `policy`, and its card.
#[cfg(feature = "checkpoints")]
pub fn load_row(
    row: &str,
    cache: &bunsen::data::resources::ResourceCache,
    device: &burn::tensor::Device,
    policy: bunsen::data::formats::LoadPolicy,
) -> std::sync::Arc<
    bunsen::kits::images::support::card::ImageModelConstruct<
        bunsen::blocks::images::models::dense_prediction::DensePredictionModel,
    >,
> {
    bunsen::kits::images::segmentation::yolo::pretrained::default_yolo_sem_factory()
        .expect("the yolo semantic segmenter factory")
        .load_construct(row, cache, device, policy)
        .unwrap_or_else(|e| panic!("load {row}: {e:#}"))
}

#[cfg(feature = "checkpoints")]
pub mod checks;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod models;

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row is a catalog row of the semantic segmentation kit.
    #[test]
    fn test_every_row_is_a_catalog_row() {
        let factory =
            bunsen::kits::images::segmentation::yolo::pretrained::default_yolo_sem_factory()
                .unwrap();
        for row in ROWS {
            let (provider, _) = factory
                .lookup(row)
                .unwrap_or_else(|e| panic!("{row}: {e:#}"));
            assert_eq!(provider, "catalog", "{row}");
        }
    }

    /// Every row has its fixture, readable, over every photo: 19 classes,
    /// logits at stride 8 of an input padded to multiples of 32, a class map
    /// of the classes, and few near ties.
    #[test]
    fn test_fixture_integrity() {
        for row in ROWS {
            let fixture = read_fixture(row);
            assert_eq!(fixture.names.len(), 19, "{row}");
            assert_eq!(fixture.names[0], "road", "{row}");
            for photo in &fixture.photos {
                let what = format!("{row} {}", photo.stem);
                assert_eq!(photo.logit_mean.len(), 19, "{what}");
                assert_eq!(photo.logit_mean_abs.len(), 19, "{what}");
                assert_eq!(photo.input_sha256.len(), 64, "{what}");
                assert!(photo.input_hw.iter().all(|s| s % 32 == 0), "{what}");
                assert_eq!(photo.logits_hw, photo.input_hw.map(|s| s / 8), "{what}");
                assert!(photo.class_map.iter().all(|&c| c < 19), "{what}");
                let pixels = photo.class_map.len();
                assert!(photo.near_ties.iter().all(|&i| i < pixels), "{what}");
                assert!(photo.near_ties.len() < pixels / 100, "{what}: near ties");
            }
        }
    }

    /// Segments are distinct, as `cargo validate` needs them.
    #[test]
    fn test_segments_are_distinct() {
        let mut segments: Vec<_> = ROWS.iter().map(|r| segment(r)).collect();
        segments.sort();
        segments.dedup();
        assert_eq!(segments.len(), ROWS.len());
        assert_eq!(photo_stem(&PHOTOS[0]), "golden_retriever");
    }
}
