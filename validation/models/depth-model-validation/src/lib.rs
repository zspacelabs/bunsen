//! # Depth model validation
//!
//! bunsen's depth estimators against the `ultralytics` package: the
//! `yolo_depth` kit's rows (`ultralytics/yolo26n-depth` …), parameterised by
//! catalog row. Their fixtures come from
//! `validation/tools/agpl/gen_ultralytics_depth_fixtures.py` (AGPL-3.0).
//!
//! The images are the workspace's committed CC0 photos
//! ([`PHOTOS`]). What is committed is what the reference
//! computes from them, per row, in `testdata/<segment>.safetensors`
//! ([`RowFixture`]): the model's map summarised (its statistics, and its
//! average over `8x8` blocks) and the source's depth map summarised (its
//! statistics, and a `32x32` grid of its pixels). The reference's
//! preprocessed inputs are pixels, and stay in the local cache
//! ([`FIXTURES`]).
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

pub use validation_support::photos::PHOTOS;
use validation_support::photos::{
    PhotoFixtureLayout,
    PhotoHeader,
    SafetensorsFixture,
    read_photo_headers,
};

/// The `test => "row"` pairs of [`ROWS`]: `rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
#[macro_export]
macro_rules! rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            yolo26n_depth => "ultralytics/yolo26n-depth",
            yolo26s_depth => "ultralytics/yolo26s-depth",
            yolo26m_depth => "ultralytics/yolo26m-depth",
            yolo26l_depth => "ultralytics/yolo26l-depth",
            yolo26x_depth => "ultralytics/yolo26x-depth",
        );
    };
}
rows!(
    /// The rows with committed fixtures, by bunsen's row name.
    pub const ROWS
);

/// Where the crate's fixtures and the reference's inputs are, and what
/// makes them.
pub const FIXTURES: PhotoFixtureLayout = PhotoFixtureLayout {
    manifest_dir: env!("CARGO_MANIFEST_DIR"),
    area: "depth",
    plan_bin: "depth-fixture-plan",
    generator: "validation/tools/agpl/gen_ultralytics_depth_fixtures.py",
};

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

/// One photo's part of a row's fixture: the reference's answers on it.
#[derive(Debug, Clone)]
pub struct PhotoFixture {
    /// The photo, its size and the reference's input of it.
    pub header: PhotoHeader,
    /// The reference's map's `[height, width]`.
    pub map_hw: [usize; 2],
    /// The model's map's mean, mean of its log, least and greatest value.
    pub map_stats: [f32; 4],
    /// The model's map averaged over [`POOL`]-sided blocks, row-major.
    pub map_pooled: Vec<f32>,
    /// The source's depth map's mean, least and greatest value.
    pub source_stats: [f32; 3],
    /// The source's depth map at the [`grid`]'s pixels, row-major.
    pub source_samples: Vec<f32>,
}

impl AsRef<PhotoHeader> for PhotoFixture {
    fn as_ref(&self) -> &PhotoHeader {
        &self.header
    }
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

/// Reads a row's committed fixture.
///
/// # Panics
/// When it is missing or malformed, or its photos are not [`PHOTOS`].
pub fn read_fixture(row: &str) -> RowFixture {
    use std::collections::BTreeMap;

    let file = SafetensorsFixture::open(FIXTURES.fixture_path(row));
    file.assert_row(row);
    let pool: usize = file.metadata("pool");
    let grid_side: usize = file.metadata("grid");
    assert_eq!((pool, grid_side), (POOL, GRID), "{}", file.path().display());
    let map_hw: BTreeMap<String, [usize; 2]> = file.metadata("map_hw");
    let photos = read_photo_headers(&file)
        .into_iter()
        .map(|header| {
            let s = &header.stem;
            let tensor = |name: &str| file.f32(&format!("{name}_{s}")).0;
            PhotoFixture {
                map_hw: map_hw[s],
                map_stats: tensor("map_stats").try_into().expect("4 map statistics"),
                map_pooled: tensor("map_pooled"),
                source_stats: tensor("source_stats")
                    .try_into()
                    .expect("3 source statistics"),
                source_samples: tensor("source_samples"),
                header,
            }
        })
        .collect();
    RowFixture {
        input_key: file.metadata("input_key"),
        norm_eps: file.metadata("norm_eps"),
        head_width: file.metadata("head_width"),
        calibration: file.metadata("calibration"),
        predictor: file.metadata("predictor"),
        photos,
    }
}

pub use validation_support::weights_cache;

/// `row`'s build, resolved through the depth estimation kit's factory.
#[cfg(feature = "checkpoints")]
pub fn resolve_row(
    row: &str,
    cache: &bunsen::data::resources::ResourceCache,
) -> bunsen::data::builds::BuildRef {
    bunsen::kits::images::depth::yolo::pretrained::default_yolo_depth_factory()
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
        .load_construct(row, cache, device, policy)
        .unwrap_or_else(|e| panic!("load {row}: {e:#}"))
}

#[cfg(feature = "checkpoints")]
pub mod checks;

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod models;

#[cfg(test)]
mod tests {
    use validation_support::segment;

    use super::*;

    /// Every row is a catalog row of the depth estimation kit.
    #[test]
    fn test_every_row_is_a_catalog_row() {
        let factory = bunsen::kits::images::depth::yolo::pretrained::default_yolo_depth_factory();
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
                let what = format!("{row} {}", photo.header.stem);
                assert_eq!(photo.header.input_sha256.len(), 64, "{what}");
                assert_eq!(photo.header.input_hw, [768, 768], "{what}");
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
        assert_eq!(PHOTOS[0].stem(), "golden_retriever");
    }
}
