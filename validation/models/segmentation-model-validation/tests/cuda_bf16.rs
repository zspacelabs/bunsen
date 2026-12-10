//! The semantic segmenter rows held in half precision on CUDA, against their
//! float64 references.
//!
//! `f16::` holds the `yolo-sem` kit's rows: their release files store
//! float16, and CUDA accelerates it, so [`LoadPolicy::performance`] keeps the
//! weights in f16. Each row runs the path `bunsen-tool images segment` takes
//! there: its f32 eval input into the f16 model, the class map made in f32.
//! Its logits and class maps are held to the reference's within [`F16`].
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
use segmentation_model_validation::{
    checks::{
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
/// f32 (its f32 island, the norms placed in f32 at load): at most 5.3e-3 on a
/// class's logit mean (`yolo26n-sem`'s goldfish); at most 5.5e-4 of a class
/// map's pixels off the near ties not the reference's (`yolo26m-sem`'s dog,
/// about 95 pixels of 174,000: region edges where two logits cross within
/// f16's error). The bounds are about three times the largest.
const F16: Tolerances = Tolerances {
    logit_mean: Tolerance {
        relative: 0.0,
        absolute: 0.015,
    },
    class_map: 1.5e-3,
};

/// `row` loaded under [`LoadPolicy::performance`] on CUDA computes in f16,
/// and its logits and class maps on the fixture's inputs are the reference's
/// within [`F16`].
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
        worst = worst.max(check_photo(&what, model, card, photo, input, &F16));
    }
    println!("{row} f16: worst {worst:?}");
}

/// The `yolo-sem` kit's rows, in f16.
mod f16 {
    use super::*;

    #[test]
    #[serial_test::serial]
    fn yolo26n_sem() {
        check_f16_row("ultralytics/yolo26n-sem");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26s_sem() {
        check_f16_row("ultralytics/yolo26s-sem");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26m_sem() {
        check_f16_row("ultralytics/yolo26m-sem");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26l_sem() {
        check_f16_row("ultralytics/yolo26l-sem");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26x_sem() {
        check_f16_row("ultralytics/yolo26x-sem");
    }
}
