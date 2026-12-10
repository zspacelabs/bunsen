//! # Depth model validation
//!
//! bunsen's depth estimators against the `ultralytics` package: the
//! `yolo-depth` kit's rows (`ultralytics/yolo26n-depth` …), parameterised by
//! catalog row. Their fixtures come from
//! `validation/tools/agpl/gen_ultralytics_depth_fixtures.py` (AGPL-3.0).
//!
//! The images are the workspace's committed CC0 photos
//! ([`bunsen_test_images::ALL`]). What is committed is what the reference
//! computes from them, per row, in `testdata/<segment>.safetensors`
//! ([`RowFixture`]): the model's map summarised (its statistics, and its
//! average over `8x8` blocks) and the source's depth map summarised (its
//! statistics, and a `32x32` grid of its pixels). The reference's
//! preprocessed inputs are pixels, and stay in the local cache
//! ([`inputs_path`]).
//!
//! ## Making the fixtures
//!
//! A fresh checkout runs two steps before the checks can run:
//!
//! 1. `cargo run -p depth-model-validation --features checkpoints --bin
//!    depth-fixture-plan > plan.json`: resolves each row through bunsen,
//!    fetches its release file into the cache, and writes the plan: each row's
//!    checkpoint path, eval transform, and where its inputs and fixture go, and
//!    the photos.
//! 2. `python -I validation/tools/agpl/gen_ultralytics_depth_fixtures.py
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
//! preprocessed input (its digest the fixture's): bunsen's depth map at
//! stride 4, its statistics and its block averages; and the source's depth
//! map through the driver, its statistics and its grid of pixels; each
//! relative to the reference's. bunsen's own preprocessing of the same photo
//! is held to the reference's input: the same size, and the pixels at a
//! tolerance, so a decoder difference never hides in the model check.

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
    "ultralytics/yolo26n-depth",
    "ultralytics/yolo26s-depth",
    "ultralytics/yolo26m-depth",
    "ultralytics/yolo26l-depth",
    "ultralytics/yolo26x-depth",
];

/// The photos every fixture covers: the workspace's committed ones.
pub const PHOTOS: [ImageFixture; 6] = bunsen_test_images::ALL;

/// The side of the blocks the fixture averages the model's map over.
pub const POOL: usize = 8;

/// The side of the grid of source pixels the fixture samples.
pub const GRID: usize = 32;

/// The grid's positions along a side of `side` pixels: `(i · (side - 1) +
/// 15) / 31` for `i` in `0..32`, the corners included (the fixture's).
pub fn grid(side: usize) -> Vec<usize> {
    (0..GRID)
        .map(|i| (i * (side - 1) + (GRID - 1) / 2) / (GRID - 1))
        .collect()
}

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
        &["validation", "depth"],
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
    /// The reference's map's `[height, width]`.
    pub map_hw: [usize; 2],
    /// The SHA-256 of the reference's input's float32 bytes.
    pub input_sha256: String,
    /// The model's map's mean, mean of its log, least and greatest value.
    pub map_stats: [f32; 4],
    /// The model's map averaged over [`POOL`]-sided blocks, row-major.
    pub map_pooled: Vec<f32>,
    /// The source's depth map's mean, least and greatest value.
    pub source_stats: [f32; 3],
    /// The source's depth map at the [`grid`]'s pixels, row-major.
    pub source_samples: Vec<f32>,
}

/// A row's committed fixture: the release file's facts and each photo's
/// answers.
#[derive(Debug, Clone)]
pub struct RowFixture {
    /// The key of the inputs the answers are of.
    pub input_key: String,
    /// Its batch norms' epsilons.
    pub norm_eps: Vec<f64>,
    /// Its head's width.
    pub head_width: usize,
    /// Its head's calibration, `[a, b]`.
    pub calibration: [f64; 2],
    /// The predictor's arguments.
    pub predictor: PredictorArgs,
    /// Each photo's answers, in [`PHOTOS`]' order.
    pub photos: Vec<PhotoFixture>,
}

/// The reference predictor's arguments a fixture records.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct PredictorArgs {
    /// Its image size.
    pub imgsz: usize,
    /// Whether it stretches the image to the size.
    pub scale_fill: bool,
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
    let pool: usize = metadata(&bytes, "pool", &path);
    let grid_side: usize = metadata(&bytes, "grid", &path);
    assert_eq!((pool, grid_side), (POOL, GRID), "{}", path.display());
    let shas: BTreeMap<String, String> = metadata(&bytes, "input_sha256", &path);
    let input_hw: BTreeMap<String, [usize; 2]> = metadata(&bytes, "input_hw", &path);
    let map_hw: BTreeMap<String, [usize; 2]> = metadata(&bytes, "map_hw", &path);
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
            let tensor = |name: &str| f32_tensor(&file, &format!("{name}_{s}"), &path).0;
            PhotoFixture {
                stem: s.clone(),
                source_hw: meta.source_hw,
                input_hw: input_hw[s],
                map_hw: map_hw[s],
                input_sha256: shas[s].clone(),
                map_stats: tensor("map_stats").try_into().expect("4 map statistics"),
                map_pooled: tensor("map_pooled"),
                source_stats: tensor("source_stats")
                    .try_into()
                    .expect("3 source statistics"),
                source_samples: tensor("source_samples"),
            }
        })
        .collect();
    RowFixture {
        input_key: metadata(&bytes, "input_key", &path),
        norm_eps: metadata(&bytes, "norm_eps", &path),
        head_width: metadata(&bytes, "head_width", &path),
        calibration: metadata(&bytes, "calibration", &path),
        predictor: metadata(&bytes, "predictor", &path),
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
            "{}: {e}: the preprocessed inputs are made locally: run `depth-fixture-plan`, then \
             `validation/tools/agpl/gen_ultralytics_depth_fixtures.py` (the crate's docs)",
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

/// `row`'s build, resolved through the depth estimation kit's factory.
#[cfg(feature = "checkpoints")]
pub fn resolve_row(
    row: &str,
    cache: &bunsen::data::resources::ResourceCache,
) -> bunsen::data::builds::BuildRef {
    bunsen::kits::images::depth::yolo::pretrained::default_yolo_depth_factory()
        .expect("the yolo depth estimator factory")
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
    bunsen::kits::images::depth::yolo::pretrained::default_yolo_depth_factory()
        .expect("the yolo depth estimator factory")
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

    /// Every row is a catalog row of the depth estimation kit.
    #[test]
    fn test_every_row_is_a_catalog_row() {
        let factory =
            bunsen::kits::images::depth::yolo::pretrained::default_yolo_depth_factory().unwrap();
        for row in ROWS {
            let (provider, _) = factory
                .lookup(row)
                .unwrap_or_else(|e| panic!("{row}: {e:#}"));
            assert_eq!(provider, "catalog", "{row}");
        }
    }

    /// Every row has its fixture, readable, over every photo: a 768x768
    /// input, a map at stride 4, its block averages and the source's grid of
    /// pixels, every depth positive and the statistics in order.
    #[test]
    fn test_fixture_integrity() {
        for row in ROWS {
            let fixture = read_fixture(row);
            assert_eq!(fixture.head_width, 256, "{row}");
            assert_eq!(fixture.norm_eps, [1e-3], "{row}");
            assert!(fixture.predictor.scale_fill, "{row}");
            for photo in &fixture.photos {
                let what = format!("{row} {}", photo.stem);
                assert_eq!(photo.input_sha256.len(), 64, "{what}");
                assert_eq!(photo.input_hw, [768, 768], "{what}");
                assert_eq!(photo.map_hw, [192, 192], "{what}");
                assert_eq!(
                    photo.map_pooled.len(),
                    (192 / POOL) * (192 / POOL),
                    "{what}"
                );
                assert_eq!(photo.source_samples.len(), GRID * GRID, "{what}");
                let [mean, _, low, high] = photo.map_stats;
                assert!(0.0 < low && low <= mean && mean <= high, "{what}: the map");
                let [mean, low, high] = photo.source_stats;
                assert!(
                    0.0 < low && low <= mean && mean <= high,
                    "{what}: the source"
                );
                assert!(
                    photo.source_samples.iter().all(|&v| low <= v && v <= high),
                    "{what}: the samples"
                );
            }
        }
    }

    /// The grid holds both corners, in order.
    #[test]
    fn test_grid() {
        let g = grid(341);
        assert_eq!((g[0], g[GRID - 1]), (0, 340));
        assert!(g.windows(2).all(|w| w[0] < w[1]));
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
