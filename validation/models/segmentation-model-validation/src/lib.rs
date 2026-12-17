//! # Segmentation model validation
//!
//! bunsen's semantic segmenters against the `ultralytics` package: the
//! `yolo_sem` kit's rows (`ultralytics/yolo26n-sem` …), parameterised by
//! catalog row. Their fixtures come from
//! `validation/tools/agpl/gen_ultralytics_sem_fixtures.py` (AGPL-3.0).
//!
//! The images are the workspace's committed CC0 photos
//! ([`PHOTOS`]). The rows are trained on street scenes
//! (Cityscapes); the bus is one, the rest are not, and every photo gets a
//! class map all the same. What is committed is what the reference computes
//! from them, per row, in `testdata/<segment>.safetensors` ([`RowFixture`]).
//! The reference's preprocessed inputs are pixels, and stay in the local
//! cache ([`FIXTURES`]).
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
            yolo26n_sem => "ultralytics/yolo26n-sem",
            yolo26s_sem => "ultralytics/yolo26s-sem",
            yolo26m_sem => "ultralytics/yolo26m-sem",
            yolo26l_sem => "ultralytics/yolo26l-sem",
            yolo26x_sem => "ultralytics/yolo26x-sem",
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
    area: "segmentation",
    plan_bin: "segmentation-fixture-plan",
    generator: "validation/tools/agpl/gen_ultralytics_sem_fixtures.py",
};

/// One photo's part of a row's fixture: the reference's answers on it.
#[derive(Debug, Clone)]
pub struct PhotoFixture {
    /// The photo, its size and the reference's input of it.
    pub header: PhotoHeader,
    /// The reference's logit map's `[height, width]`.
    pub logits_hw: [usize; 2],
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

/// Reads a row's committed fixture.
///
/// # Panics
/// When it is missing or malformed, or its photos are not [`PHOTOS`].
pub fn read_fixture(row: &str) -> RowFixture {
    use std::collections::BTreeMap;

    let file = SafetensorsFixture::open(FIXTURES.fixture_path(row));
    file.assert_row(row);
    let logits_hw: BTreeMap<String, [usize; 2]> = file.metadata("logits_hw");
    let photos = read_photo_headers(&file)
        .into_iter()
        .map(|header| {
            let s = &header.stem;
            let [h, w] = header.source_hw;
            let class_map = decode_runs(
                file.raw(&format!("class_runs_{s}"), safetensors::Dtype::U8),
                file.raw(&format!("run_lengths_{s}"), safetensors::Dtype::I32),
                h * w,
                &format!("{} {s}", file.path().display()),
            );
            PhotoFixture {
                logits_hw: logits_hw[s],
                logit_mean: file.f32(&format!("logit_mean_{s}")).0,
                logit_mean_abs: file.f32(&format!("logit_mean_abs_{s}")).0,
                class_map,
                near_ties: file.indices(&format!("near_ties_{s}")),
                header,
            }
        })
        .collect();
    RowFixture {
        input_key: file.metadata("input_key"),
        names: file.metadata("names"),
        norm_eps: file.metadata("norm_eps"),
        predictor: file.metadata("predictor"),
        tie: file.metadata("tie"),
        photos,
    }
}

pub use validation_support::weights_cache;

/// `row`'s build, resolved through the semantic segmentation kit's factory.
#[cfg(feature = "checkpoints")]
pub fn resolve_row(
    row: &str,
    cache: &bunsen::data::resources::ResourceCache,
) -> bunsen::data::builds::BuildRef {
    bunsen::kits::images::segmentation::yolo::pretrained::default_yolo_sem_factory()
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

    /// Every row is a catalog row of the semantic segmentation kit.
    #[test]
    fn test_every_row_is_a_catalog_row() {
        let factory =
            bunsen::kits::images::segmentation::yolo::pretrained::default_yolo_sem_factory();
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
                let what = format!("{row} {}", photo.header.stem);
                assert_eq!(photo.logit_mean.len(), 19, "{what}");
                assert_eq!(photo.logit_mean_abs.len(), 19, "{what}");
                assert_eq!(photo.header.input_sha256.len(), 64, "{what}");
                assert!(photo.header.input_hw.iter().all(|s| s % 32 == 0), "{what}");
                assert_eq!(
                    photo.logits_hw,
                    photo.header.input_hw.map(|s| s / 8),
                    "{what}"
                );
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
        assert_eq!(PHOTOS[0].stem(), "golden_retriever");
    }
}
