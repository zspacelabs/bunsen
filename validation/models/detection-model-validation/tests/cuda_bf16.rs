//! The detector rows held in half precision on CUDA, against their float64
//! references.
//!
//! `f16::` holds the `yolo` kit's detector rows: their release files store
//! float16, and CUDA accelerates it, so [`LoadPolicy::performance`] keeps
//! the weights in f16. Each row runs the path `bunsen-tool images detect` takes
//! there: its f32 eval input into the f16 model, the box maps decoded in f32.
//! Its raw maps, decoded best points and detections are held to the
//! reference's within [`F16`].
//!
//! The device is CUDA's, its default float f32. A test binary of its own, so
//! the f32 suites stay off CUDA. Needs `checkpoints`, `gpu-tests` and
//! `cuda`.
#![cfg(all(feature = "checkpoints", feature = "gpu-tests", feature = "cuda"))]

use bunsen::{
    data::formats::LoadPolicy,
    kits::images::support::dense::ImageDensePredictor,
};
use burn::tensor::{
    DType,
    Device,
};
use detection_model_validation::{
    checks::{
        DetectionTolerance,
        Tolerance,
        Tolerances,
        Worst,
        check_card,
        check_photo,
        photo_inputs,
    },
    load_row,
    read_fixture,
    weights_cache,
};

/// How far a row's f16 values may be from the reference's float64 ones.
///
/// Measured (2026-12-09, card 1): at most 0.011 on a raw channel's mean,
/// 2.8 input pixels on a decoded corner (`yolov8n`, a goldfish point scoring
/// under 0.3) and 0.017 on a class score; every photo's detections the
/// reference's, their scores within 0.0025, their corners within 1.3 source
/// pixels but one: `yolov8s`'s cat, 3.6 pixels off at `IoU` 0.975, a
/// neighbouring point of a near-equal score winning the suppression. The
/// reference's own f16 (torch on the CPU) is up to 3.2 input pixels from its
/// float64 on a decoded corner (`yolov8n`) and 0.009 on a score. The bounds
/// are about twice the largest; the corner's 1.5 times the reference's own.
const F16: Tolerances = Tolerances {
    raw_mean: Tolerance {
        relative: 0.0,
        absolute: 0.03,
    },
    corner: Tolerance {
        relative: 0.0,
        absolute: 5.0,
    },
    score: Tolerance {
        relative: 0.0,
        absolute: 0.03,
    },
    detection: DetectionTolerance {
        corner: 2.0,
        min_iou: Some(0.95),
        score: 0.01,
    },
};

/// `row` loaded under [`LoadPolicy::performance`] on CUDA computes in f16,
/// and its maps, decode and detections on the fixture's inputs are the
/// reference's within [`F16`].
fn check_f16_row(row: &str) {
    let device = Device::cuda(0);
    let fixture = read_fixture(row);
    let cache = weights_cache();
    let construct = load_row(row, &cache, &device, LoadPolicy::performance());
    let (model, card) = (&construct.model, &construct.card);
    check_card(row, model, card, &fixture);
    let inputs = photo_inputs(row, &fixture, &device);
    let dense = model.forward_dense(inputs[0].clone());
    assert_eq!(
        dense.sets[0].maps[0].dtype(),
        DType::F16,
        "{row}: performance() keeps the release file's f16 where CUDA accelerates it"
    );

    let mut worst = Worst::default();
    for (input, photo) in inputs.into_iter().zip(&fixture.photos) {
        let what = format!("{row} {} f16", photo.stem);
        worst = worst.max(check_photo(
            &what, model, card, &fixture, photo, input, &F16,
        ));
    }
    println!("{row} f16: worst {worst:?}");
}

/// The `yolo` kit's detector rows, in f16.
mod f16 {
    use super::*;

    #[test]
    #[serial_test::serial]
    fn yolov8n() {
        check_f16_row("ultralytics/yolov8n");
    }

    #[test]
    #[serial_test::serial]
    fn yolov8s() {
        check_f16_row("ultralytics/yolov8s");
    }

    #[test]
    #[serial_test::serial]
    fn yolov8m() {
        check_f16_row("ultralytics/yolov8m");
    }

    #[test]
    #[serial_test::serial]
    fn yolov8l() {
        check_f16_row("ultralytics/yolov8l");
    }

    #[test]
    #[serial_test::serial]
    fn yolov8x() {
        check_f16_row("ultralytics/yolov8x");
    }
}
