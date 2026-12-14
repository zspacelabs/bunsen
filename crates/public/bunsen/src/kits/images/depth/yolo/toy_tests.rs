//! The toy depth estimator against the reference's own.
//!
//! `testdata/yolo/toy_26_depth.pt` is a tiny seeded depth estimator saved as a
//! release file is (a pickled module, in float16), and its `.safetensors` its
//! answers in float64 on those weights
//! (`validation/tools/agpl/gen_yolo_det_toy_fixtures.py`), on a `64x96` batch:
//! `YOLO26`'s depth table at depth 0.5, width 0.125, a head width of 32, the
//! calibration `a` 0.875, `b` 0.25.
//!
//! It is the [`YoloDepthEstimatorContractConfig`] of the same scale; the
//! release file reads as the kit reads one, widened to f32; the backbone's
//! taps, the levels, the depth, and each image's depth map as a `50x60`
//! source stretched into the input are checked against the reference's.

use alloc::{
    format,
    vec::Vec,
};

use burn::tensor::{
    FloatDType,
    Tensor,
};
use serial_test::serial;

use super::{
    YOLO_DEPTH_SET,
    YoloDepthEstimatorContractConfig,
};
use crate::{
    blocks::images::models::dense_prediction::DensePredictionModel,
    burner::module::{
        ModuleInit,
        ToStructureConfig,
        module_param_shapes,
    },
    kits::images::support::{
        dense::ImageDensePredictor,
        ultralytics::{
            interop::read_ultralytics_tensors,
            load_ultralytics_tensors,
        },
        yolo::{
            YoloGeneration,
            YoloScaleConfig,
        },
    },
    ops::images::source_maps::{
        SourceFrame,
        maps_to_source,
    },
    support::testing::{
        ToyFixture,
        assert_io_close,
        guarded_performance_device,
        testdata,
    },
};

/// The source size the toy's depth maps are of, stretched into the `64x96`
/// input.
const SOURCE: [usize; 2] = [50, 60];

#[test]
#[serial]
fn test_26_depth_toy_is_the_references() {
    let (device, _memory) = guarded_performance_device();
    let policy = YoloDepthEstimatorContractConfig::new(
        YoloGeneration::V26,
        YoloScaleConfig::new(0.5, 0.125, 1024),
    )
    .with_head_width(32);
    let mut model: DensePredictionModel = policy.to_structure().init(&device);
    let tensors = read_ultralytics_tensors(&testdata!("yolo/toy_26_depth.pt")).unwrap();
    let loaded = load_ultralytics_tensors(&mut model, &policy, tensors, Some(FloatDType::F32))
        .expect("load the toy depth estimator");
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
            .all(|n| n.ends_with(".num_batches_tracked")),
        "unused: {:?}",
        loaded.unused
    );

    let fixture = ToyFixture::load(testdata!("yolo/toy_26_depth.safetensors"), &device);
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
    let set = dense.take(YOLO_DEPTH_SET).unwrap();
    assert_eq!(set.strides, [[4, 4]]);
    let [depth]: [Tensor<4>; 1] = set.maps.try_into().unwrap();
    assert_io_close("depth", depth.clone(), fixture.io::<4>("depth"));

    // Each image's depth map, through the op, against the reference
    // predictor's.
    let want: Tensor<3> = fixture.io("depth_map");
    let [batch, _, h, w] = depth.dims();
    for b in 0..batch {
        let frame = SourceFrame {
            input: [64, 96],
            content_offset: [0, 0],
            content_size: [64, 96],
            size: SOURCE,
        };
        let got = maps_to_source(
            depth.clone().narrow(0, b, 1).reshape([1, h, w]),
            &frame,
            true,
        );
        assert_io_close(&format!("depth map {b}"), got, want.clone().narrow(0, b, 1));
    }
}
