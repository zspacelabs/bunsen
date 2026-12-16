//! Each row's model against the reference, on the committed photos.

use bunsen::{
    data::formats::LoadPolicy,
    kits::images::support::eval::try_eval_input_with_geometry,
    support::{
        images::try_open_image,
        testing::{
            guarded_performance_device,
            tensor_to_vec_as,
        },
    },
};
use burn::tensor::FloatDType;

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
    let inputs = photo_inputs(row, &fixture, &device);

    let mut worst = Worst::default();
    let (mut pre_mean, mut pre_max) = (0f32, 0f32);
    for (photo, (input, fixture_photo)) in PHOTOS.iter().zip(inputs.iter().zip(&fixture.photos)) {
        let what = format!("{row} {}", fixture_photo.stem);
        worst = worst.max(check_photo(
            &what,
            model,
            card,
            fixture_photo,
            input.clone(),
            &tol,
        ));

        // bunsen's own preprocessing of the photo, against the reference's.
        let image = try_open_image(photo.path()).expect("open the photo");
        let (ours, geometry) =
            try_eval_input_with_geometry(&card.transform, &image, &device).expect("the input");
        assert_eq!(geometry.source, fixture_photo.source_hw, "{what}");
        assert_eq!(ours.dims()[1..], input.dims()[2..], "{what}: input size");
        let (ours, theirs) = (
            tensor_to_vec_as::<f32, _>(&ours),
            tensor_to_vec_as::<f32, _>(&input),
        );
        let diffs: Vec<f32> = ours
            .iter()
            .zip(&theirs)
            .map(|(a, b)| (a - b).abs())
            .collect();
        let mean = diffs.iter().sum::<f32>() / diffs.len() as f32;
        let max = diffs.iter().copied().fold(0f32, f32::max);
        pre_mean = pre_mean.max(mean);
        pre_max = pre_max.max(max);
        assert!(
            mean <= PREPROCESS.0 && max <= PREPROCESS.1,
            "{what}: bunsen's preprocessing is {mean:.4} on average, {max:.4} at most, from the \
             reference's"
        );
    }
    println!("{row}: worst {worst:?}; preprocessing mean {pre_mean:.4e} max {pre_max:.4e}");
}

/// The Ultralytics depth estimator rows, against the `ultralytics`
/// package.
mod ultralytics {
    use super::*;

    #[test]
    #[serial_test::serial]
    fn yolo26n_depth() {
        check_row("ultralytics/yolo26n-depth");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26s_depth() {
        check_row("ultralytics/yolo26s-depth");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26m_depth() {
        check_row("ultralytics/yolo26m-depth");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26l_depth() {
        check_row("ultralytics/yolo26l-depth");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26x_depth() {
        check_row("ultralytics/yolo26x-depth");
    }
}
