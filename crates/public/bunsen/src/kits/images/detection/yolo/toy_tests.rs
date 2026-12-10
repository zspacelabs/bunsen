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
//!   block's units nested (m, l and x's rule);
//! - `toy_26_det` and `toy_26_det_deep`: `YOLO26`'s, at the same two rules,
//!   with its second tower copy and its top-k.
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
    TensorData,
    activation::sigmoid,
};
use serial_test::serial;

use super::{
    YOLO_BOX_SET,
    YOLO_CLASS_SET,
    YOLO_ONE_TO_ONE_BOX_SET,
    YOLO_ONE_TO_ONE_CLASS_SET,
    YOLO_SUPPRESSION_MODE,
    YOLO_TOP_K_MODE,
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
        select_boxes,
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

/// `YOLO26` at n's rule: one bin, a residual pooling aggregation with an
/// unactivated entry, nested fusion blocks, the last a pair then an attention
/// layer; two tower copies, the second selected by top-k.
#[test]
#[serial]
fn test_26_toy_is_the_references() {
    let policy = YoloDetectorContractConfig::new(
        YoloGeneration::V26,
        YoloScaleConfig::new(0.5, 0.125, 1024),
    )
    .with_num_classes(10)
    .with_bins(1);
    check_toy("toy_26_det", &policy);
}

/// `YOLO26` at m, l and x's rule.
#[test]
#[serial]
fn test_26_deep_toy_is_the_references() {
    let policy = YoloDetectorContractConfig::new(
        YoloGeneration::V26,
        YoloScaleConfig::new(1.0, 0.125, 512).with_nested_units(true),
    )
    .with_num_classes(10)
    .with_bins(1);
    check_toy("toy_26_det_deep", &policy);
}

/// The toy `name` (`testdata/yolo/{name}.pt` and `.safetensors`), as
/// `policy`, against the reference's answers: the taps, the levels, each tower
/// copy's raw maps, the first copy's decoded predictions, and, for a toy with
/// a second copy, its top-k rows.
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
    let card = policy.detection_card();
    let suppression = card
        .modes
        .iter()
        .find(|m| m.name == YOLO_SUPPRESSION_MODE)
        .expect("a suppression mode");
    // Every tower set's maps are at the levels' strides.
    let strides = dense.set(YOLO_BOX_SET).unwrap().strides.clone();
    let boxes = dense.take(YOLO_BOX_SET).unwrap().maps;
    let classes = dense.take(YOLO_CLASS_SET).unwrap().maps;
    let mut copies = vec![("", boxes.clone(), classes.clone())];
    if fixture.has("box_o2o_0") {
        copies.push((
            "_o2o",
            dense.take(YOLO_ONE_TO_ONE_BOX_SET).unwrap().maps,
            dense.take(YOLO_ONE_TO_ONE_CLASS_SET).unwrap().maps,
        ));
    }
    for (suffix, copy_boxes, copy_classes) in &copies {
        for (i, (b, c)) in copy_boxes.iter().zip(copy_classes).enumerate() {
            assert_io_close(
                &format!("box{suffix} {i}"),
                b.clone(),
                fixture.io::<4>(&format!("box{suffix}_{i}")),
            );
            assert_io_close(
                &format!("class{suffix} {i}"),
                c.clone(),
                fixture.io::<4>(&format!("class{suffix}_{i}")),
            );
        }
    }
    let decoded = decode_boxes(&boxes, &strides, &suppression.decode).unwrap();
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

    // The top-k of the second copy: the card's default mode, at the toy's `k`
    // and no threshold, against the head's own selection, row for row.
    if fixture.has("top_k") {
        let top_k = card.default_mode();
        assert_eq!(top_k.name, YOLO_TOP_K_MODE);
        let (_, o2o_boxes, o2o_classes) = &copies[1];
        let want: Tensor<3> = fixture.io("top_k");
        let [batch, k, _] = want.dims();
        let selected = select_boxes(
            decode_boxes(o2o_boxes, &strides, &top_k.decode).unwrap(),
            sigmoid(flatten_levels(o2o_classes)),
            &top_k
                .selection
                .clone()
                .with_max_detections(k)
                .with_confidence(0.0),
        )
        .unwrap();
        let rows: Vec<f32> = selected
            .iter()
            .flat_map(|image| {
                assert_eq!(image.len(), k, "every pair scores above 0");
                image.iter().flat_map(|d| {
                    let [x1, y1, x2, y2] = d.xyxy;
                    [x1, y1, x2, y2, d.score, d.class as f32]
                })
            })
            .collect();
        let device = want.device();
        assert_io_close(
            "top-k rows",
            Tensor::<3>::from_data(TensorData::new(rows, [batch, k, 6]), &device),
            want,
        );
    }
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
