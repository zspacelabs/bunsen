//! The depth estimator rows held in half precision on CUDA, against their
//! float64 references.
//!
//! `f16::` holds the `yolo-depth` kit's rows: their release files store
//! float16, and CUDA accelerates it, so [`LoadPolicy::performance`] keeps the
//! weights in f16. Each row runs the path `bunsen-tool images depth` takes
//! there: its f32 eval input into the f16 model, the depth map made in f32.
//! Its maps are held to the reference's within [`F16`].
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
use depth_model_validation::{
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

/// How far a row's f16 depths may be from the reference's float64 ones,
/// relatively.
///
/// Measured (2026-12-10, card 1), each conv block's norm and activation in
/// f32 (its f32 island, the norms placed in f32 at load): at most 2.2e-2 on
/// the map and 1.4e-2 on the depth map (`yolo26l-depth`'s dog, its least
/// depth 0.091 m against 0.089 m); every other row at most 5.2e-3. The bounds
/// are about three times the largest.
const F16: Tolerances = Tolerances {
    map: Tolerance { relative: 0.06 },
    source: Tolerance { relative: 0.04 },
};

/// `row` loaded under [`LoadPolicy::performance`] on CUDA computes in f16,
/// and its maps on the fixture's inputs are the reference's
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

/// The `yolo-depth` kit's rows, in f16.
mod f16 {
    use super::*;

    #[test]
    #[serial_test::serial]
    fn yolo26n_depth() {
        check_f16_row("ultralytics/yolo26n-depth");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26s_depth() {
        check_f16_row("ultralytics/yolo26s-depth");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26m_depth() {
        check_f16_row("ultralytics/yolo26m-depth");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26l_depth() {
        check_f16_row("ultralytics/yolo26l-depth");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26x_depth() {
        check_f16_row("ultralytics/yolo26x-depth");
    }
}
