//! The toy models against the reference's own.
//!
//! `testdata/yolo/` holds two tiny seeded `YOLOv8` classifiers, each saved as
//! a release file is (a pickled module, in float16), and their answers in
//! float64 on those weights
//! (`validation/tools/agpl/gen_yolo_cls_toy_fixtures.py`): the `YOLOv8` layer
//! table at width 0.125 and 10 classes, at depth 0.33 on 32x32 images, and at
//! depth 0.67 on 40x40 images, whose stages see odd sizes. Each is the
//! [`YoloClassifierContractConfig`] of the same scale. The release file reads
//! as the kit reads one, widened to f32; the stem's and each stage's output,
//! the pooled features and the logits are checked against the reference's.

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
/// from its release file, built at `depth`, are the reference's.
fn check_toy(
    name: &str,
    depth: f64,
) {
    let (device, _memory) = guarded_performance_device();
    let policy = YoloClassifierContractConfig::new(
        YoloGeneration::V8,
        YoloScaleConfig::new(depth, 0.125, 1024),
    )
    .with_num_classes(10);
    let checkpoint = testdata!("yolo").join(format!("{name}.pt"));
    check_image_toy(
        testdata!("yolo").join(format!("{name}.safetensors")),
        &policy,
        |model, weights| {
            assert!(weights.is_empty(), "{name}: the answers hold no weights");
            let tensors = read_ultralytics_tensors(&checkpoint)?;
            yolo_classifier_rekey(&policy)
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
    check_toy("toy_v8_cls", 0.33);
}

/// `YOLOv8`'s table at depth 0.67 (2, 4, 4, 2 pairs), on odd stage sizes.
#[test]
#[serial]
fn test_v8_deep_toy_is_the_references() {
    check_toy("toy_v8_cls_deep", 0.67);
}
