//! Each row's model against timm's, on `ImageNet`'s validation images.

use bunsen::{
    data::{
        datasets::try_read_webdataset,
        formats::LoadPolicy,
    },
    kits::images::{
        classification::pretrained::image_kit_factories,
        support::eval::try_eval_input,
    },
    support::{
        images::try_decode_image,
        testing::{
            NamedBound,
            NamedTolerance,
            TestBackend,
            guarded_performance_device,
            tensor_to_vec_as,
        },
    },
};
use burn::{
    Tensor,
    tensor::{
        DType,
        Device,
        FloatDType,
    },
};
use validation_support::{
    photos::input_key,
    top1,
};

use super::*;

/// How far bunsen's own preprocessing may be from timm's input, on average
/// over every value, in normalised units: `image`'s resize against `PIL`'s.
/// One bound on every backend: the gap is the resize's.
///
/// Its worst measurement on each backend and dtype is in the tolerance
/// ledger, `validation/tolerances.yml` (`timm` / `timm preprocess mean`).
const PREPROCESS_MEAN_ABS: NamedBound = NamedBound::new("timm preprocess mean", 0.01_f32 as f64);

/// The largest `|a - b|`, and whether every value is within `tolerance` on
/// `device`'s backend; a NaN on either side is a miss, and the largest
/// difference infinite. The comparison goes into the tolerance report, when
/// one is asked for ([`NamedTolerance::report_comparison`]).
#[track_caller]
fn compare(
    what: &str,
    actual: &[f32],
    expected: &[f32],
    tolerance: &NamedTolerance,
    device: &Device,
) {
    let (rel, abs) = tolerance.rel_abs_on(TestBackend::of(device));
    let (rel, abs) = (rel as f32, abs as f32);
    assert_eq!(actual.len(), expected.len(), "{what}: lengths");
    tolerance.report_comparison(actual, expected, device);
    let mut worst = 0f32;
    let mut misses = 0usize;
    for (a, e) in actual.iter().zip(expected) {
        let d = (a - e).abs();
        if d.is_nan() {
            worst = f32::INFINITY;
            misses += 1;
            continue;
        }
        worst = worst.max(d);
        if d > abs + rel * e.abs() {
            misses += 1;
        }
    }
    println!("{what}: max |bunsen - timm| = {worst:.3e}");
    assert_eq!(
        misses, 0,
        "{what}: {misses} values out of {} (max {worst:.3e})",
        tolerance.name
    );
}

/// `row`'s model, its weights loaded in f32 at least, against its fixture,
/// within its block family's tolerance ([`TimmBlockFamily::tolerance`]).
fn check_row(row: &str) {
    let (device, _memory) = guarded_performance_device();
    let tolerance = TimmBlockFamily::of_row(
        &image_kit_factories().expect("the image kits' factories"),
        row,
    )
    .tolerance();
    let fixture = read_fixture(row);
    let cache = weights_cache();
    let (model, card) = load_row(
        row,
        &cache,
        &device,
        LoadPolicy::min_precision(FloatDType::F32),
    );
    let card = &card;
    let key = input_key(&card.transform);
    assert_eq!(
        key, fixture.input_key,
        "{row}: the card's transform is the fixture's"
    );

    let inputs = read_inputs(&cache, &key);
    assert_eq!(
        inputs.sha256, fixture.input_sha256,
        "{row}: the local inputs are the fixture's"
    );
    let images = inputs.to_tensor(&device);

    let logits = tensor_to_vec_as::<f32, _>(&model.forward_logits(images.clone()));
    compare(
        &format!("{row} logits"),
        &logits,
        &fixture.logits,
        tolerance,
        &device,
    );
    compare(
        &format!("{row} pre-logits"),
        &tensor_to_vec_as::<f32, _>(&model.forward_pooled(images)),
        &fixture.pre_logits,
        tolerance,
        &device,
    );
    let ours = top1(&logits, fixture.classes);
    assert_eq!(ours, top1(&fixture.logits, fixture.classes), "{row}: top-1");
    // The shard's labels are `ImageNet`-1k classes: another head's top-1
    // agrees with timm's, but isn't scored against them.
    if fixture.classes == 1000 {
        let correct = ours
            .iter()
            .zip(&fixture.labels)
            .filter(|(a, b)| a == b)
            .count();
        println!("{row}: {correct}/{IMAGES} top-1 correct against the labels");
    }

    // bunsen's own preprocessing of the same images, against timm's input.
    let samples = try_read_webdataset(
        &validation_shard(&cache),
        Some(&["jpg", "cls"]),
        Some(IMAGES),
    )
    .expect("read the shard");
    assert_eq!(
        samples.iter().map(|s| s.key.as_str()).collect::<Vec<_>>(),
        fixture.keys,
        "{row}: the shard's first samples are the fixture's"
    );
    let ours: Vec<Tensor<3>> = samples
        .iter()
        .map(|s| {
            let image = try_decode_image(s.field("jpg").unwrap()).expect("decode");
            try_eval_input(&card.transform, &image, &device).expect("bunsen's eval input")
        })
        .collect();
    let ours = tensor_to_vec_as::<f32, _>(&Tensor::stack::<4>(ours, 0).cast(DType::F32));
    let mean_abs = ours
        .iter()
        .zip(&inputs.values)
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / ours.len() as f32;
    println!("{row}: bunsen's preprocessing, mean |bunsen - timm| = {mean_abs:.4}");
    PREPROCESS_MEAN_ABS.assert_holds(
        &format!("{row}: bunsen's preprocessing, from timm's on average"),
        mean_abs as f64,
        &device,
    );
}

/// The torchvision rows.
mod torchvision {
    use super::*;

    torchvision_rows!(check_row);
}

/// The timm hub rows.
mod timm {
    use super::*;

    hub_rows!(check_row);
}

/// The Ultralytics rows, against the `ultralytics` package.
mod ultralytics {
    use super::*;

    ultralytics_rows!(check_row);
}
