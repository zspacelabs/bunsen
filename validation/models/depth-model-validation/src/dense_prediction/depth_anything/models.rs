//! Each row's model against the reference, on the committed photos.

use bunsen::{
    data::formats::LoadPolicy,
    support::testing::guarded_performance_device,
};
use burn::tensor::FloatDType;
use validation_support::photos::{
    PreprocessGap,
    preprocess_gap,
};

use super::*;
use crate::dense_prediction::depth_anything::checks::*;

/// `row`'s model, its weights loaded in f32 at least, against its fixture.
fn check_row(row: &str) {
    let (device, _memory) = guarded_performance_device();
    let fixture = read_fixture(row);
    let cache = weights_cache();
    let construct = load_row(
        row,
        &cache,
        &device,
        LoadPolicy::min_precision(FloatDType::F32),
    );
    let (model, card) = (&construct.model, &construct.card);
    check_card(row, model, card, &fixture);
    let inputs = FIXTURES.photo_inputs(row, &cache, &fixture.input_key, &fixture.photos, &device);

    let mut worst = Worst::default();
    let mut preprocessing = PreprocessGap::default();
    for (photo, (input, fixture_photo)) in PHOTOS.iter().zip(inputs.iter().zip(&fixture.photos)) {
        let what = format!("{row} {}", fixture_photo.header.stem);
        worst = worst.max(check_photo(
            &what,
            model,
            card,
            fixture_photo,
            input.clone(),
            f32_tolerances(&fixture),
        ));

        // bunsen's own preprocessing of the photo, against the reference's.
        let gap = preprocess_gap(&what, &card.transform, photo, &fixture_photo.header, input);
        preprocessing = preprocessing.max(gap);
        PREPROCESS.assert_holds(&what, gap, &device);
    }
    println!(
        "{row}: worst {worst:?}; preprocessing mean {:.4e} max {:.4e}",
        preprocessing.mean, preprocessing.max
    );
}

/// The Depth Anything V2 rows, against `transformers`.
mod depth_anything {
    use super::*;

    depth_anything_rows!(check_row);
}
