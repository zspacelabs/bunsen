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
use crate::checks::*;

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
    let tol = f32_tolerances(&device);
    let inputs = FIXTURES.photo_inputs(row, &cache, &fixture.input_key, &fixture.photos, &device);

    let mut worst = Worst::default();
    let mut preprocessing = PreprocessGap::default();
    for (photo, (input, fixture_photo)) in PHOTOS.iter().zip(inputs.iter().zip(&fixture.photos)) {
        let what = format!("{row} {}", fixture_photo.header.stem);
        worst = worst.max(check_photo(
            &what,
            model,
            card,
            &fixture,
            fixture_photo,
            input.clone(),
            &tol,
        ));

        // bunsen's own preprocessing of the photo, against the reference's.
        let gap = preprocess_gap(&what, &card.transform, photo, &fixture_photo.header, input);
        preprocessing = preprocessing.max(gap);
        assert!(
            gap.mean <= PREPROCESS.0 && gap.max <= PREPROCESS.1,
            "{what}: bunsen's preprocessing is {:.4} on average, {:.4} at most, from the \
             reference's",
            gap.mean,
            gap.max
        );
    }
    println!(
        "{row}: worst {worst:?}; preprocessing mean {:.4e} max {:.4e}",
        preprocessing.mean, preprocessing.max
    );
}

/// The Ultralytics detector rows, against the `ultralytics` package.
mod ultralytics {
    use super::*;

    rows!(check_row);
}
