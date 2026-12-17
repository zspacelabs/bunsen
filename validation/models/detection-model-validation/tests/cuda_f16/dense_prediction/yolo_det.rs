//! The detector rows held in f16 on CUDA, against their float64 references.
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
    support::testing::{
        NamedBound,
        NamedTolerance,
    },
};
use burn::tensor::{
    DType,
    Device,
};
use detection_model_validation::{
    dense_prediction::yolo_det::{
        FIXTURES,
        checks::{
            Tolerances,
            Worst,
            check_card,
            check_photo,
        },
        load_row,
        read_fixture,
        weights_cache,
    },
    rows,
};

/// How far a row's f16 values may be from the reference's float64 ones,
/// each conv block's norm and activation in f32 (its f32 island, the norms
/// placed in f32 at load) and the grouped convs summing in f32.
///
/// Every photo's detections are the reference's, in each mode, but where
/// f16's rounding decides between two near-equal answers: a neighbouring
/// point of a near-equal score can win the suppression, matched by `IoU`
/// ([`Tolerances::detection_iou_shortfall`]), and a detection scoring at the
/// threshold can drop. A class score's worst can be where the reference's
/// own f16 (torch on the CPU) is already off its float64; a mask parts from
/// the reference's at its edge, where its logits cross 0 within f16's error.
///
/// Their worst measurements on each backend and dtype are in the tolerance
/// ledger, `validation/tolerances.yml` (`detection` / `detection f16 raw
/// mean`, `detection f16 decoded corner`, `detection f16 class score`,
/// `detection f16 matched corner`, `detection f16 matched score`, `detection
/// f16 matched IoU shortfall`, `detection f16 mask IoU shortfall`).
const F16: Tolerances = Tolerances {
    raw_mean: NamedTolerance::new("detection f16 raw mean", 0.0, 0.03),
    corner: NamedTolerance::new("detection f16 decoded corner", 0.0, 10.0),
    score: NamedTolerance::new("detection f16 class score", 0.0, 0.2),
    detection_corner: NamedBound::new("detection f16 matched corner", 2.0_f32 as f64),
    detection_score: NamedBound::new("detection f16 matched score", 0.02_f32 as f64),
    detection_iou_shortfall: Some(NamedBound::new(
        "detection f16 matched IoU shortfall",
        (1.0_f32 - 0.95_f32) as f64,
    )),
    mask_iou_shortfall: NamedBound::new("detection f16 mask IoU shortfall", 1.0 - 0.985),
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
    let inputs = FIXTURES.photo_inputs(row, &cache, &fixture.input_key, &fixture.photos, &device);
    let dense = model.forward_dense(inputs[0].clone());
    assert_eq!(
        dense.sets[0].maps[0].dtype(),
        DType::F16,
        "{row}: performance() keeps the release file's f16 where CUDA accelerates it"
    );

    let mut worst = Worst::default();
    for (input, photo) in inputs.into_iter().zip(&fixture.photos) {
        let what = format!("{row} {} f16", photo.header.stem);
        worst = worst.max(check_photo(
            &what, model, card, &fixture, photo, input, &F16,
        ));
    }
    println!("{row} f16: worst {worst:?}");
}

/// The `yolo_det` kit's detector and segmenter rows, in f16.
mod f16 {
    use super::*;

    rows!(check_f16_row);
}
