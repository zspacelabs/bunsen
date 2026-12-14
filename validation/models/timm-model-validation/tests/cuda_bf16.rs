//! The image rows held in half precision on CUDA, against their float64
//! references.
//!
//! `f16::` holds the `yolo_cls` kit's rows: their release files store
//! float16, and CUDA accelerates it, so [`LoadPolicy::performance`] keeps
//! the weights in f16. Each row runs the path `bunsen-tool images classify`
//! takes there: its f32 eval input into the f16 model. Its logits are held to
//! the reference's within [`F16_LOGITS`], and its top class to the reference's
//! on every image.
//!
//! The device is CUDA's, its default float f32. A test binary of its own, so
//! the f32 suites stay off CUDA. Needs `checkpoints`, `gpu-tests` and
//! `cuda`.
#![cfg(all(feature = "checkpoints", feature = "gpu-tests", feature = "cuda"))]

use bunsen::{
    data::formats::LoadPolicy,
    kits::images::{
        classification::{
            driver::ImageClassifier,
            yolo::pretrained::default_yolo_cls_factory,
        },
        support::encoder::ImagePooledEncoder,
    },
};
use burn::{
    Tensor,
    tensor::{
        DType,
        Device,
        TensorData,
    },
};
use timm_model_validation::{
    input_key,
    inputs_path,
    read_fixture,
    read_inputs,
    weights_cache,
};

/// How far a row's f16 logits may be from the reference's float64 ones, per
/// value: `|bunsen - reference| <= absolute + relative * |reference|`, as
/// `(relative, absolute)`.
///
/// Measured (2026-12-08, card 1): `YOLOv8` 0.027 to 0.032, on logits up to
/// 33 in size, `YOLO11` 0.018 to 0.032 and `YOLO26` 0.021 to 0.030, every
/// top class the reference's; the reference's own f16 (torch on the CPU) is
/// 0.014 to 0.026 from its float64 on `YOLOv8`. The absolute bound is about
/// 1.5 times the largest.
///
/// It holds because the f16 convs sum in f32
/// ([`Conv2dVariantOptions::forward`](bunsen::ops::conv::Conv2dVariantOptions::forward)
/// runs them as `unfold_conv2d` on CUDA): cubecl's direct conv kernel, which
/// sums in f16, put the same rows at 0.11 to 0.41
/// (`crates/dev/burn_bug_repro/src/half_conv.rs`).
const F16_LOGITS: (f32, f32) = (0.0, 0.05);

/// The values of `x` as `f32`s.
fn host<const D: usize>(x: Tensor<D>) -> Vec<f32> {
    x.cast(DType::F32)
        .into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap()
}

/// The top class of each row of `[n, classes]` values.
fn top1(
    values: &[f32],
    classes: usize,
) -> Vec<usize> {
    values
        .chunks_exact(classes)
        .map(|row| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        })
        .collect()
}

/// `row` loaded under [`LoadPolicy::performance`] on CUDA holds f16 weights,
/// and its logits on the fixture's input are the reference's within
/// [`F16_LOGITS`], its top classes the same.
fn check_f16_row(row: &str) {
    let device = Device::cuda(0);
    let fixture = read_fixture(row);
    let cache = weights_cache();
    let construct = default_yolo_cls_factory()
        .unwrap()
        .load_construct(row, &cache, &device, LoadPolicy::performance())
        .unwrap_or_else(|e| panic!("load {row}: {e:#}"));
    let model = &construct.model;
    assert_eq!(
        model.head.fc.as_ref().expect("a head").weight.val().dtype(),
        DType::F16,
        "{row}: performance() keeps the release file's f16 where CUDA accelerates it"
    );
    let key = input_key(&construct.card.transform);
    assert_eq!(key, fixture.input_key, "{row}: the fixture's transform");
    let (inputs, shape, sha) = read_inputs(&inputs_path(&cache, &key));
    assert_eq!(sha, fixture.input_sha256, "{row}: the fixture's inputs");
    let images = Tensor::<4>::from_data(TensorData::new(inputs, shape), &device);

    let logits = host(model.forward_logits(images));
    let (rel, abs) = F16_LOGITS;
    let mut worst = 0f32;
    let mut misses = 0;
    for (a, e) in logits.iter().zip(&fixture.logits) {
        let d = (a - e).abs();
        worst = worst.max(d);
        // A NaN is a miss: it is never within a tolerance.
        misses += usize::from(d.is_nan() || d > abs + rel * e.abs());
    }
    println!(
        "{row} f16 logits: max |bunsen - reference| = {worst:.3e}, d_features {}",
        model.d_features()
    );
    assert_eq!(
        misses, 0,
        "{row}: {misses} f16 logits out (max {worst:.3e})"
    );
    assert_eq!(
        top1(&logits, fixture.classes),
        top1(&fixture.logits, fixture.classes),
        "{row}: f16 top-1"
    );
}

/// The `yolo_cls` kit's rows, in f16.
mod f16 {
    use super::*;

    #[test]
    #[serial_test::serial]
    fn yolov8n_cls() {
        check_f16_row("ultralytics/yolov8n-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolov8s_cls() {
        check_f16_row("ultralytics/yolov8s-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolov8m_cls() {
        check_f16_row("ultralytics/yolov8m-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolov8l_cls() {
        check_f16_row("ultralytics/yolov8l-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolov8x_cls() {
        check_f16_row("ultralytics/yolov8x-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo11n_cls() {
        check_f16_row("ultralytics/yolo11n-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo11s_cls() {
        check_f16_row("ultralytics/yolo11s-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo11m_cls() {
        check_f16_row("ultralytics/yolo11m-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo11l_cls() {
        check_f16_row("ultralytics/yolo11l-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo11x_cls() {
        check_f16_row("ultralytics/yolo11x-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26n_cls() {
        check_f16_row("ultralytics/yolo26n-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26s_cls() {
        check_f16_row("ultralytics/yolo26s-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26m_cls() {
        check_f16_row("ultralytics/yolo26m-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26l_cls() {
        check_f16_row("ultralytics/yolo26l-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26x_cls() {
        check_f16_row("ultralytics/yolo26x-cls");
    }
}
