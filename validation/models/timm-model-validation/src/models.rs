//! Each row's model against timm's, on `ImageNet`'s validation images.

use bunsen::{
    data::{
        datasets::try_read_webdataset,
        formats::LoadPolicy,
    },
    kits::images::support::eval::try_eval_input,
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

/// How far bunsen's float32 (on wgpu) may be from timm's float64, per
/// value: `|bunsen - timm| <= absolute + relative * |timm|`. Measured on the
/// rows (2026-11-26): at most 2.7e-4 on an `ImageNet`-1k logit
/// (`beit3_base_patch16_224.in22k_ft_in1k`, where timm's own float32 is
/// 1.2e-4 from its float64; a `ResNet`'s at most 3.4e-5) and 2.7e-4 on an
/// `ImageNet`-12k one, whose logits are larger (`resnetaa50d.sw_in12k`);
/// 1.9e-4 on a feature (`flexivit_small.1200ep_in1k`; a `ResNet`'s at most
/// 2.6e-5). The absolute `2e-4` is twice timm's own float32 error there:
/// timm's float32 is 9.3e-5 from its float64 on that row's features, on the
/// CPU, and a GPU sums in another order; the relative is `1e-4`.
///
/// On CUDA, whose TF32 matmuls round differently: relative `1e-4` and
/// absolute `2e-2`, about twice its largest error in validation's cuda f32
/// pass (5.1e-3, a `ResNet`'s logit).
const TIMM: NamedTolerance =
    NamedTolerance::new("timm", 1e-4, 2e-4).on_backend(TestBackend::Cuda, 1e-4, 2e-2);

/// How far bunsen's own preprocessing may be from timm's input, on average
/// over every value, in normalised units: `image`'s resize against `PIL`'s.
/// Measured on the rows (2026-11-24): 0.0028 to 0.0034.
const PREPROCESS_MEAN_ABS: NamedBound = NamedBound::new("timm preprocess mean", 0.01_f32 as f64);

/// The largest `|a - b|`, and whether every value is within [`TIMM`] on
/// `device`'s backend; a NaN on either side is a miss, and the largest
/// difference infinite. The comparison goes into the tolerance report, when
/// one is asked for ([`NamedTolerance::report_comparison`]).
#[track_caller]
fn compare(
    what: &str,
    actual: &[f32],
    expected: &[f32],
    device: &Device,
) {
    let (rel, abs) = TIMM.rel_abs_on(TestBackend::of(device));
    let (rel, abs) = (rel as f32, abs as f32);
    assert_eq!(actual.len(), expected.len(), "{what}: lengths");
    TIMM.report_comparison(actual, expected, device);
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
        TIMM.name
    );
}

/// `row`'s model, its weights loaded in f32 at least, against its fixture.
fn check_row(row: &str) {
    let (device, _memory) = guarded_performance_device();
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
    compare(&format!("{row} logits"), &logits, &fixture.logits, &device);
    compare(
        &format!("{row} pre-logits"),
        &tensor_to_vec_as::<f32, _>(&model.forward_pooled(images)),
        &fixture.pre_logits,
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
