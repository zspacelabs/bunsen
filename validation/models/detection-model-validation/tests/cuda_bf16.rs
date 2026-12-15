//! The detector rows held in half precision on CUDA, against their float64
//! references.
//!
//! `f16::` holds the `yolo_det` kit's detector rows: their release files store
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
/// Measured (2026-12-09, card 1), each conv block's norm and activation in
/// f32 (its f32 island, the norms placed in f32 at load) and the grouped
/// convs summing in f32: at most 0.0094 on a raw channel's mean, 4.6 input
/// pixels on a decoded corner (`yolo26n`) and 0.105 on a class score at a
/// best point (`yolo11x`'s goldfish, scoring 0.35; the reference's own f16,
/// torch on the CPU, is 0.069 there; every other row 0.031 or less). Every
/// photo's detections are the reference's, in each mode, their scores within
/// 0.0081 (`yolo26n`), their corners within 1.3 source pixels but one:
/// `yolo11s`'s cat, a neighbouring point of a near-equal score winning the
/// suppression, matched at `IoU` 0.957; and `yolo11x`'s banana scoring 0.2500,
/// the threshold, which f16 drops. The segmenters' masks are at least 0.9959
/// `IoU` with the reference's (`yolo26n-seg`'s dog; a mask's edge where its
/// logits cross 0 within f16's error), every detection the reference's in
/// each mode. The bounds are about twice the largest; the masks' about three
/// times its shortfall.
const F16: Tolerances = Tolerances {
    raw_mean: Tolerance {
        relative: 0.0,
        absolute: 0.03,
    },
    corner: Tolerance {
        relative: 0.0,
        absolute: 10.0,
    },
    score: Tolerance {
        relative: 0.0,
        absolute: 0.2,
    },
    detection: DetectionTolerance {
        corner: 2.0,
        min_iou: Some(0.95),
        score: 0.02,
    },
    mask_iou: 0.985,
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

/// The `yolo_det` kit's detector and segmenter rows, in f16.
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

    #[test]
    #[serial_test::serial]
    fn yolo11n() {
        check_f16_row("ultralytics/yolo11n");
    }

    #[test]
    #[serial_test::serial]
    fn yolo11s() {
        check_f16_row("ultralytics/yolo11s");
    }

    #[test]
    #[serial_test::serial]
    fn yolo11l() {
        check_f16_row("ultralytics/yolo11l");
    }

    #[test]
    #[serial_test::serial]
    fn yolo11m() {
        check_f16_row("ultralytics/yolo11m");
    }

    #[test]
    #[serial_test::serial]
    fn yolo11x() {
        check_f16_row("ultralytics/yolo11x");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26n() {
        check_f16_row("ultralytics/yolo26n");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26s() {
        check_f16_row("ultralytics/yolo26s");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26l() {
        check_f16_row("ultralytics/yolo26l");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26m() {
        check_f16_row("ultralytics/yolo26m");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26x() {
        check_f16_row("ultralytics/yolo26x");
    }
    #[test]
    #[serial_test::serial]
    fn yolo26n_seg() {
        check_f16_row("ultralytics/yolo26n-seg");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26s_seg() {
        check_f16_row("ultralytics/yolo26s-seg");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26m_seg() {
        check_f16_row("ultralytics/yolo26m-seg");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26l_seg() {
        check_f16_row("ultralytics/yolo26l-seg");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26x_seg() {
        check_f16_row("ultralytics/yolo26x-seg");
    }
}
