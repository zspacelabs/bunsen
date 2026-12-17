//! The semantic segmenter rows held in f16 on CUDA, against their
//! float64 references.
//!
//! `f16::` holds the `yolo_sem` kit's rows: their release files store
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
    support::testing::{
        NamedBound,
        NamedTolerance,
    },
};
use burn::tensor::{
    DType,
    Device,
};
use segmentation_model_validation::{
    dense_prediction::yolo_sem::{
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
/// placed in f32 at load). A class map's pixels off the near ties part from
/// the reference's at region edges, where two logits cross within f16's
/// error.
///
/// Their worst measurements on each backend and dtype are in the tolerance
/// ledger, `validation/tolerances.yml` (`segmentation` / `segmentation f16
/// logit mean`, `segmentation f16 class map`).
const F16: Tolerances = Tolerances {
    logit_mean: NamedTolerance::new("segmentation f16 logit mean", 0.0, 0.015),
    class_map: NamedBound::new("segmentation f16 class map", 1.5e-3),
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
        worst = worst.max(check_photo(&what, model, card, photo, input, &F16));
    }
    println!("{row} f16: worst {worst:?}");
}

/// The `yolo_sem` kit's rows, in f16.
mod f16 {
    use super::*;

    rows!(check_f16_row);
}
