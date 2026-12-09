//! The toy detectors against the reference's own.
//!
//! Each `testdata/yolo/toy_*_det*.pt` is a tiny seeded detector saved as a
//! release file is (a pickled module, in float16), and its `.safetensors` its
//! answers in float64 on those weights
//! (`validation/tools/agpl/gen_yolo_det_toy_fixtures.py`), on a `64x96`
//! batch, 10 classes:
//! - `toy_v8_det`: `YOLOv8`'s detection table at depth 0.33, width 0.125;
//! - `toy_11_det`: `YOLO11`'s at depth 0.5, width 0.125 (n's rule: the fusion's
//!   blocks narrow residual pairs, the last nested);
//! - `toy_11_det_deep`: `YOLO11`'s at depth 1.0, width 0.125, cap 512, every
//!   block's units nested (m, l and x's rule).
//!
//! Each is the [`YoloDetectorContractConfig`] of the same scale; the release
//! file reads as the kit reads one, widened to f32; the backbone's taps, the
//! fused levels, each level's raw box and class maps and the decoded
//! predictions are checked against the reference's.

use alloc::{
    format,
    vec,
    vec::Vec,
};

use burn::tensor::{
    DType,
    Tensor,
    activation::sigmoid,
};
use serial_test::serial;

use super::{
    YOLO_BOX_SET,
    YOLO_CLASS_SET,
    YoloDetectorContractConfig,
    interop::ultralytics::load_yolo_detector_tensors,
};
use crate::{
    blocks::images::models::dense_prediction::DensePredictionModel,
    burner::module::{
        ModuleInit,
        ToStructureConfig,
        module_param_shapes,
    },
    errors::testing::ErrorMatcher,
    kits::images::support::{
        dense::ImageDensePredictor,
        ultralytics::{
            YoloGeneration,
            YoloScaleConfig,
            interop::read_ultralytics_tensors,
        },
    },
    ops::images::boxes::{
        decode_boxes,
        flatten_levels,
    },
    support::testing::{
        ToyFixture,
        assert_io_close,
        guarded_performance_device,
        testdata,
    },
};

/// The v8 toy's policy: `YOLOv8` at depth 0.33, width 0.125, 10 classes.
fn toy_policy() -> YoloDetectorContractConfig {
    YoloDetectorContractConfig::new(YoloGeneration::V8, YoloScaleConfig::new(0.33, 0.125, 1024))
        .with_num_classes(10)
}

#[test]
#[serial]
fn test_v8_toy_is_the_references() {
    check_toy("toy_v8_det", &toy_policy());
}

/// `YOLO11` at n's rule: residual pairs in the fusion, the last block
/// nested, depthwise class towers.
#[test]
#[serial]
fn test_11_toy_is_the_references() {
    let policy = YoloDetectorContractConfig::new(
        YoloGeneration::V11,
        YoloScaleConfig::new(0.5, 0.125, 1024),
    )
    .with_num_classes(10);
    check_toy("toy_11_det", &policy);
}

/// `YOLO11` at m, l and x's rule: every cross-stage block nested, two units.
#[test]
#[serial]
fn test_11_deep_toy_is_the_references() {
    let policy = YoloDetectorContractConfig::new(
        YoloGeneration::V11,
        YoloScaleConfig::new(1.0, 0.125, 512).with_nested_units(true),
    )
    .with_num_classes(10);
    check_toy("toy_11_det_deep", &policy);
}

/// The toy `name` (`testdata/yolo/{name}.pt` and `.safetensors`), as
/// `policy`, against the reference's answers.
fn check_toy(
    name: &str,
    policy: &YoloDetectorContractConfig,
) {
    let (device, _memory) = guarded_performance_device();
    let mut model: DensePredictionModel = policy.to_structure().init(&device);
    let tensors = read_ultralytics_tensors(&testdata!(format!("yolo/{name}.pt"))).unwrap();
    let loaded = load_yolo_detector_tensors(&mut model, policy, tensors, Some(DType::F32))
        .expect("load the toy detector");
    let mut expected: Vec<_> = module_param_shapes(&model)
        .into_iter()
        .map(|p| p.path)
        .collect();
    let mut applied = loaded.applied;
    expected.sort();
    applied.sort();
    assert_eq!(applied, expected, "every parameter loads");
    assert!(
        loaded
            .unused
            .iter()
            .all(|n| n.ends_with(".num_batches_tracked") || n.contains(".dfl.")),
        "unused: {:?}",
        loaded.unused
    );

    let fixture = ToyFixture::load(testdata!(format!("yolo/{name}.safetensors")), &device);
    let images: Tensor<4> = fixture.io("images");
    for (i, tap) in model.forward_taps(images.clone()).into_iter().enumerate() {
        assert_io_close(
            &format!("tap {i}"),
            tap,
            fixture.io::<4>(&format!("tap_{i}")),
        );
    }
    for (i, level) in model.forward_levels(images.clone()).into_iter().enumerate() {
        assert_io_close(
            &format!("level {i}"),
            level,
            fixture.io::<4>(&format!("level_{i}")),
        );
    }
    let mut dense = model.forward_dense(images);
    let boxes = dense.take(YOLO_BOX_SET).unwrap();
    let classes = dense.take(YOLO_CLASS_SET).unwrap();
    for (i, (b, c)) in boxes.iter().zip(&classes).enumerate() {
        assert_io_close(
            &format!("box {i}"),
            b.clone(),
            fixture.io::<4>(&format!("box_{i}")),
        );
        assert_io_close(
            &format!("class {i}"),
            c.clone(),
            fixture.io::<4>(&format!("class_{i}")),
        );
    }
    let decoded = decode_boxes(&boxes, &dense.strides, &policy.detection_card().decode).unwrap();
    let xy1 = decoded.clone().narrow(1, 0, 2);
    let xy2 = decoded.narrow(1, 2, 2);
    let centre_size = Tensor::cat(vec![(xy1.clone() + xy2.clone()) / 2.0, xy2 - xy1], 1);
    let want: Tensor<3> = fixture.io("decoded");
    assert_io_close("boxes", centre_size, want.clone().narrow(1, 0, 4));
    assert_io_close(
        "scores",
        sigmoid(flatten_levels(&classes)),
        want.narrow(1, 4, 10),
    );
}

/// A release file whose bin table is not `0..bins` (here: a policy of 8
/// bins, the toy's 16) is refused before anything loads.
#[test]
#[serial]
fn test_the_bin_table_is_checked() {
    let (device, _memory) = guarded_performance_device();
    let policy = toy_policy().with_bins(8);
    let mut model: DensePredictionModel = policy.to_structure().init(&device);
    let tensors = read_ultralytics_tensors(&testdata!("yolo/toy_v8_det.pt")).unwrap();
    ErrorMatcher::invalid_resource()
        .message_contains("not 0..8")
        .assert_err(&load_yolo_detector_tensors(
            &mut model, &policy, tensors, None,
        ));
}
