//! # Detection model validation
//!
//! bunsen's object detectors against the `ultralytics` package: the `yolo`
//! kit's detector rows (`ultralytics/yolov8n` …, `ultralytics/yolo11n` …,
//! `ultralytics/yolo26n` …) and segmenter rows (`ultralytics/yolo26n-seg` …),
//! parameterised by catalog row. A `YOLO26` row is held in its default mode,
//! top-k on its second tower copy, and its suppression on the first beside
//! it; a segmenter's detections carry their masks in both. Their fixtures come
//! from `validation/tools/agpl/gen_ultralytics_det_fixtures.py` (AGPL-3.0).
//!
//! The images are the workspace's committed CC0 photos
//! ([`PHOTOS`]): a dog, a cat, a pizza, a bus and bananas
//! are COCO classes, so every row finds something, and a goldfish, which is
//! not one. What is committed is what the reference computes from them, per
//! row, in `testdata/<segment>.safetensors` ([`RowFixture`]). The reference's
//! preprocessed inputs are pixels, and stay in the local cache
//! ([`FIXTURES`]).
//!
//! ## Making the fixtures
//!
//! A fresh checkout runs two steps before the checks can run:
//!
//! 1. `cargo run -p detection-model-validation --features checkpoints --bin
//!    detection-fixture-plan > plan.json`: resolves each row through bunsen,
//!    fetches its release file into the cache, and writes the plan: each row's
//!    checkpoint path, eval transform, and where its inputs and fixture go, and
//!    the photos.
//! 2. `python -I validation/tools/agpl/gen_ultralytics_det_fixtures.py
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
//! preprocessed input (its digest the fixture's): bunsen's raw maps, as
//! each channel's mean and mean absolute value over every point; its decoded
//! boxes and class scores at the reference's best points; and its
//! detections, through the card's selection and back to the photo's pixels,
//! against the reference's as a set. A segmenter's mask coefficients and
//! prototypes are held as its raw maps are, and its detections come through
//! the driver, each matched detection's mask against the reference's by
//! `IoU`. bunsen's own preprocessing of the same
//! photo is held to the reference's input: the same size, and the pixels at
//! a tolerance, so a decoder difference never hides in the model check.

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
            yolov8n => "ultralytics/yolov8n",
            yolov8s => "ultralytics/yolov8s",
            yolov8m => "ultralytics/yolov8m",
            yolov8l => "ultralytics/yolov8l",
            yolov8x => "ultralytics/yolov8x",
            yolo11n => "ultralytics/yolo11n",
            yolo11s => "ultralytics/yolo11s",
            yolo11m => "ultralytics/yolo11m",
            yolo11l => "ultralytics/yolo11l",
            yolo11x => "ultralytics/yolo11x",
            yolo26n => "ultralytics/yolo26n",
            yolo26s => "ultralytics/yolo26s",
            yolo26m => "ultralytics/yolo26m",
            yolo26l => "ultralytics/yolo26l",
            yolo26x => "ultralytics/yolo26x",
            yolo26n_seg => "ultralytics/yolo26n-seg",
            yolo26s_seg => "ultralytics/yolo26s-seg",
            yolo26m_seg => "ultralytics/yolo26m-seg",
            yolo26l_seg => "ultralytics/yolo26l-seg",
            yolo26x_seg => "ultralytics/yolo26x-seg",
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
    area: "detection",
    plan_bin: "detection-fixture-plan",
    generator: "validation/tools/agpl/gen_ultralytics_det_fixtures.py",
};

/// One photo's part of a row's fixture: the reference's answers on it.
#[derive(Debug, Clone)]
pub struct PhotoFixture {
    /// The photo, its size and the reference's input of it.
    pub header: PhotoHeader,
    /// Each raw channel's mean over every point: the box channels, then the
    /// class channels.
    pub raw_mean: Vec<f32>,
    /// Each raw channel's mean absolute value over every point.
    pub raw_mean_abs: Vec<f32>,
    /// The points of the highest best class score, best first.
    pub top_index: Vec<usize>,
    /// Their decoded rows, `[top, 4 + classes]`, row-major: corners in input
    /// pixels, then the class scores.
    pub top_decoded: Vec<f32>,
    /// The selected detections, in the fixture's mode (its first): corners
    /// in source pixels, score, class.
    pub detections: Vec<[f32; 6]>,

    /// A two-mode detector's suppressed detections (its other mode), as
    /// `detections`; `None` for a detector of one mode.
    pub suppression: Option<Vec<[f32; 6]>>,

    /// A segmenter's mask-coefficient and prototype statistics; `None` for a
    /// detector.
    pub mask_stats: Option<MaskStats>,

    /// A segmenter's masks of `detections`, in order; `None` for a detector.
    pub masks: Option<Vec<ReferenceMask>>,

    /// A two-mode segmenter's masks of `suppression`, in order.
    pub suppression_masks: Option<Vec<ReferenceMask>>,
}

impl AsRef<PhotoHeader> for PhotoFixture {
    fn as_ref(&self) -> &PhotoHeader {
        &self.header
    }
}

/// A segmenter's statistics on a photo, for its fixture's mode's copy.
#[derive(Debug, Clone)]
pub struct MaskStats {
    /// Each mask-coefficient channel's mean over every point.
    pub coefficient_mean: Vec<f32>,
    /// Each mask-coefficient channel's mean absolute value.
    pub coefficient_mean_abs: Vec<f32>,
    /// Each prototype's mean over its map.
    pub prototype_mean: Vec<f32>,
    /// Each prototype's mean absolute value.
    pub prototype_mean_abs: Vec<f32>,
}

/// One of the reference's instance masks, in its input's pixels: the
/// bounding window of its set pixels and the window's pixels, row-major.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceMask {
    /// The window's top-left pixel, `[y, x]`.
    pub origin: [usize; 2],
    /// The window's `[height, width]`.
    pub size: [usize; 2],
    /// The window's pixels.
    pub bits: Vec<bool>,
}

impl ReferenceMask {
    /// Whether input pixel `(y, x)` is set.
    pub fn get(
        &self,
        y: usize,
        x: usize,
    ) -> bool {
        let ([y0, x0], [h, w]) = (self.origin, self.size);
        (y0..y0 + h).contains(&y) && (x0..x0 + w).contains(&x) && self.bits[(y - y0) * w + x - x0]
    }

    /// The `IoU` of this mask and `other` (a pixel test, over `window`, a
    /// `[y0, x0, y1, x1)` span holding both masks' set pixels).
    pub fn iou_with(
        &self,
        other: impl Fn(usize, usize) -> bool,
        window: [usize; 4],
    ) -> f64 {
        let [y0, x0, y1, x1] = window;
        let (mut inter, mut union) = (0usize, 0usize);
        for y in y0..y1 {
            for x in x0..x1 {
                let (a, b) = (self.get(y, x), other(y, x));
                inter += usize::from(a && b);
                union += usize::from(a || b);
            }
        }
        if union == 0 {
            1.0
        } else {
            inter as f64 / union as f64
        }
    }
}

/// The reference predictor's selection arguments, as the fixture states them.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct PredictorArgs {
    /// The confidence threshold.
    pub conf: f64,
    /// The overlap threshold.
    pub iou: f64,
    /// The most detections kept.
    pub max_det: usize,
    /// Whether suppression ignores the classes.
    pub agnostic_nms: bool,
}

/// One row's committed fixture: the reference's answers on the photos.
#[derive(Debug, Clone)]
pub struct RowFixture {
    /// The key of the inputs they were computed from.
    pub input_key: String,
    /// The release file's class names.
    pub names: Vec<String>,
    /// The head's bins per box side.
    pub bins: usize,
    /// The head's strides, per level.
    pub strides: Vec<usize>,
    /// The release file's batch norms' epsilons.
    pub norm_eps: Vec<f64>,
    /// The predictor's selection arguments.
    pub predictor: PredictorArgs,
    /// The detection modes the fixture holds, its own first (`top-k`, or
    /// `suppression`).
    pub modes: Vec<String>,
    /// A segmenter's mask coefficients per detection; 0 for a detector.
    pub masks: usize,
    /// Per photo, in [`PHOTOS`]' order.
    pub photos: Vec<PhotoFixture>,
}

impl RowFixture {
    /// The class count.
    pub fn classes(&self) -> usize {
        self.names.len()
    }
}

/// A mode's reference masks of a photo, under `prefix` (`""` or
/// `"suppression_"`): each window's bit-packed pixels.
fn read_masks(
    file: &SafetensorsFixture,
    prefix: &str,
    stem: &str,
) -> Vec<ReferenceMask> {
    let bits = file.raw(&format!("{prefix}mask_bits_{stem}"), safetensors::Dtype::U8);
    let windows = file.indices(&format!("{prefix}mask_windows_{stem}"));
    let offsets = file.indices(&format!("{prefix}mask_offsets_{stem}"));
    windows
        .as_chunks::<4>()
        .0
        .iter()
        .zip(offsets.windows(2))
        .map(|(&[y0, x0, h, w], span)| {
            let bytes = &bits[span[0]..span[1]];
            ReferenceMask {
                origin: [y0, x0],
                size: [h, w],
                bits: (0..h * w)
                    .map(|i| bytes[i / 8] & (0x80 >> (i % 8)) != 0)
                    .collect(),
            }
        })
        .collect()
}

/// Reads a row's committed fixture.
///
/// # Panics
/// When it is missing or malformed, or its photos are not [`PHOTOS`].
pub fn read_fixture(row: &str) -> RowFixture {
    let file = SafetensorsFixture::open(FIXTURES.fixture_path(row));
    file.assert_row(row);
    let path = file.path().display();
    let photos = read_photo_headers(&file)
        .into_iter()
        .map(|header| {
            let s = &header.stem;
            let (detections, shape) = file.f32(&format!("detections_{s}"));
            assert!(
                shape.len() == 2 && shape[1] == 6 || detections.is_empty(),
                "{path}: detections_{s} {shape:?}"
            );
            PhotoFixture {
                raw_mean: file.f32(&format!("raw_mean_{s}")).0,
                raw_mean_abs: file.f32(&format!("raw_mean_abs_{s}")).0,
                top_index: file.indices(&format!("top_index_{s}")),
                top_decoded: file.f32(&format!("top_decoded_{s}")).0,
                detections: detections.as_chunks::<6>().0.to_vec(),
                suppression: file.has(&format!("suppression_{s}")).then(|| {
                    file.f32(&format!("suppression_{s}"))
                        .0
                        .as_chunks::<6>()
                        .0
                        .to_vec()
                }),
                mask_stats: file.has(&format!("mask_mean_{s}")).then(|| MaskStats {
                    coefficient_mean: file.f32(&format!("mask_mean_{s}")).0,
                    coefficient_mean_abs: file.f32(&format!("mask_mean_abs_{s}")).0,
                    prototype_mean: file.f32(&format!("proto_mean_{s}")).0,
                    prototype_mean_abs: file.f32(&format!("proto_mean_abs_{s}")).0,
                }),
                masks: file
                    .has(&format!("mask_bits_{s}"))
                    .then(|| read_masks(&file, "", s)),
                suppression_masks: file
                    .has(&format!("suppression_mask_bits_{s}"))
                    .then(|| read_masks(&file, "suppression_", s)),
                header,
            }
        })
        .collect();
    RowFixture {
        input_key: file.metadata("input_key"),
        names: file.metadata("names"),
        bins: file.metadata("bins"),
        strides: file.metadata("strides"),
        norm_eps: file.metadata("norm_eps"),
        predictor: file.metadata("predictor"),
        // Fixtures made before a detector had two modes hold one, suppression.
        modes: if file.has_metadata("modes") {
            file.metadata("modes")
        } else {
            vec!["suppression".to_string()]
        },
        // Fixtures made before the segmenters hold no masks.
        masks: if file.has_metadata("masks") {
            file.metadata("masks")
        } else {
            0
        },
        photos,
    }
}

pub use validation_support::weights_cache;

/// `row`'s build, resolved through the detection kit's factory.
#[cfg(feature = "checkpoints")]
pub fn resolve_row(
    row: &str,
    cache: &bunsen::data::resources::ResourceCache,
) -> bunsen::data::builds::BuildRef {
    bunsen::kits::images::detection::yolo::pretrained::default_yolo_det_factory()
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
    bunsen::kits::images::detection::yolo::pretrained::default_yolo_det_factory()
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

    /// Every row is a catalog row of the detection kit.
    #[test]
    fn test_every_row_is_a_catalog_row() {
        let factory = bunsen::kits::images::detection::yolo::pretrained::default_yolo_det_factory();
        for row in ROWS {
            let (provider, _) = factory
                .lookup(row)
                .unwrap_or_else(|e| panic!("{row}: {e:#}"));
            assert_eq!(provider, "catalog", "{row}");
        }
    }

    /// Every row has its fixture, readable, over every photo.
    #[test]
    fn test_fixture_integrity() {
        for row in ROWS {
            let fixture = read_fixture(row);
            let classes = fixture.classes();
            assert_eq!(classes, 80, "{row}");
            let channels = 4 * fixture.bins + classes;
            for photo in &fixture.photos {
                let what = format!("{row} {}", photo.header.stem);
                assert_eq!(photo.raw_mean.len(), channels, "{what}");
                assert_eq!(photo.raw_mean_abs.len(), channels, "{what}");
                assert_eq!(
                    photo.top_decoded.len(),
                    photo.top_index.len() * (4 + classes),
                    "{what}"
                );
                assert_eq!(photo.header.input_sha256.len(), 64, "{what}");
                assert!(photo.header.input_hw.iter().all(|s| s % 32 == 0), "{what}");
                let segments = row.ends_with("-seg");
                assert_eq!(fixture.masks, if segments { 32 } else { 0 }, "{what}");
                assert_eq!(photo.mask_stats.is_some(), segments, "{what}");
                if let Some(stats) = &photo.mask_stats {
                    assert_eq!(stats.coefficient_mean.len(), 32, "{what}");
                    assert_eq!(stats.prototype_mean_abs.len(), 32, "{what}");
                }
                assert_eq!(
                    photo.masks.as_ref().map(Vec::len),
                    segments.then_some(photo.detections.len()),
                    "{what}: a mask per detection"
                );
                assert_eq!(
                    photo.suppression_masks.as_ref().map(Vec::len),
                    segments.then(|| photo.suppression.as_ref().map_or(0, Vec::len)),
                    "{what}: a mask per suppressed detection"
                );
                for mask in photo.masks.iter().chain(&photo.suppression_masks).flatten() {
                    assert!(mask.bits.iter().any(|&b| b), "{what}: an empty mask");
                }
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
