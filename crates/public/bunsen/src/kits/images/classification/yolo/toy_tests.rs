//! The toy models against the reference's own.
//!
//! `testdata/yolo/` holds tiny seeded YOLO classifiers, each saved as a
//! release file is (a pickled module, in float16), and their answers in
//! float64 on those weights
//! (`validation/tools/agpl/gen_yolo_cls_toy_fixtures.py`), all at width
//! 0.125 and 10 classes:
//! - the `YOLOv8` layer table at depth 0.33 on 32x32 images, and at depth 0.67
//!   on 40x40 images, whose stages see odd sizes;
//! - the `YOLO11` table at depth 0.5 on 64x64 images (narrow pairs in the first
//!   two stages, nested aggregations in the last two, the attention aggregation
//!   over 2x2), and at depth 1 with a cap of 512 under the package's size-`l`
//!   rule (every block's units nested) on 72x72 images (the attention over
//!   3x3).
//!
//! Each is the [`YoloClassifierContractConfig`] of the same scale. The release
//! file reads as the kit reads one, widened to f32; the stem's and each
//! stage's output, the pooled features and the logits are checked against the
//! reference's.

use burn::tensor::DType;
use serial_test::serial;

use super::{
    YoloClassifierContractConfig,
    YoloGeneration,
    YoloScaleConfig,
    interop::ultralytics::yolo_classifier_rekey,
};
use crate::{
    burner::module::CanonicalKeys,
    kits::images::support::{
        testing::check_image_toy,
        ultralytics::interop::read_ultralytics_tensors,
    },
    support::testing::{
        Leftover,
        guarded_performance_device,
        testdata,
    },
};

/// Every stage, the pooled features and the logits of the toy `name`, read
/// from its release file, built as `generation` at `scale`, are the
/// reference's.
fn check_toy(
    name: &str,
    generation: YoloGeneration,
    scale: YoloScaleConfig,
) {
    let (device, _memory) = guarded_performance_device();
    let policy = YoloClassifierContractConfig::new(generation, scale).with_num_classes(10);
    let checkpoint = testdata!("yolo").join(format!("{name}.pt"));
    check_image_toy(
        testdata!("yolo").join(format!("{name}.safetensors")),
        &policy,
        |model, weights| {
            assert!(weights.is_empty(), "{name}: the answers hold no weights");
            let tensors = read_ultralytics_tensors(&checkpoint)?;
            yolo_classifier_rekey(&policy)?
                .then(model.canonical_rekey())
                .apply_as(model, tensors, Some(DType::F32))
        },
        Leftover::Suffix(".num_batches_tracked"),
        &device,
    );
}

/// `YOLOv8`'s table at depth 0.33: 1, 2, 2, 1 residual pairs.
#[test]
#[serial]
fn test_v8_toy_is_the_references() {
    check_toy(
        "toy_v8_cls",
        YoloGeneration::V8,
        YoloScaleConfig::new(0.33, 0.125, 1024),
    );
}

/// `YOLOv8`'s table at depth 0.67 (2, 4, 4, 2 pairs), on odd stage sizes.
#[test]
#[serial]
fn test_v8_deep_toy_is_the_references() {
    check_toy(
        "toy_v8_cls_deep",
        YoloGeneration::V8,
        YoloScaleConfig::new(0.67, 0.125, 1024),
    );
}

/// `YOLO11`'s table at depth 0.5: one narrow pair in each of the first two
/// stages' blocks, one nested aggregation in each of the last two, and one
/// attention layer (one head) over the last stage's 2x2 map.
#[test]
#[serial]
fn test_11_toy_is_the_references() {
    check_toy(
        "toy_11_cls",
        YoloGeneration::V11,
        YoloScaleConfig::new(0.5, 0.125, 1024),
    );
}

/// `YOLO11`'s table at depth 1 under the m/l/x rule: every block's two units
/// nested aggregations, the widths capped at 512, two attention layers over
/// the last stage's 3x3 map.
#[test]
#[serial]
fn test_11_deep_toy_is_the_references() {
    check_toy(
        "toy_11_cls_deep",
        YoloGeneration::V11,
        YoloScaleConfig::new(1.0, 0.125, 512).with_nested_units(true),
    );
}
