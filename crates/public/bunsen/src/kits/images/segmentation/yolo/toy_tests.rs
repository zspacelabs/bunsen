//! The toy semantic segmenter against the reference's own.
//!
//! `testdata/yolo/toy_26_sem.pt` is a tiny seeded semantic segmenter saved as
//! a release file is (a pickled module, in float16), and its `.safetensors`
//! its answers in float64 on those weights
//! (`validation/tools/agpl/gen_yolo_det_toy_fixtures.py`), on a `64x96` batch,
//! 10 classes: `YOLO26`'s semantic table at depth 0.5, width 0.125.
//!
//! It is the [`YoloSemanticSegmenterContractConfig`] of the same scale; the
//! release file reads as the kit reads one, widened to f32; the backbone's
//! taps, the levels, the class logits, and each image's class map as a
//! `50x60` source letterboxed into the input are checked against the
//! reference's.

use alloc::{
    format,
    vec::Vec,
};

use burn::tensor::{
    DType,
    Tensor,
};
use serial_test::serial;

use super::{
    YOLO_SEMANTIC_CLASS_SET,
    YoloSemanticSegmenterContractConfig,
    interop::ultralytics::load_yolo_semantic_segmenter_tensors,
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
            YoloGeneration,
            YoloScaleConfig,
            interop::read_ultralytics_tensors,
        },
    },
    ops::images::{
        class_maps::class_map,
        source_maps::SourceFrame,
    },
    support::testing::{
        ToyFixture,
        assert_io_close,
        guarded_performance_device,
        int_tensor_to_vec,
        tensor_to_vec_as,
        testdata,
    },
};

/// The source size the toy's class maps are of, and where the letterbox put
/// it in the `64x96` input: scaled by 1.28 to `64x77`, 9 pixels from the left.
const SOURCE: [usize; 2] = [50, 60];
const CONTENT_OFFSET: [usize; 2] = [0, 9];
const CONTENT_SIZE: [usize; 2] = [64, 77];

/// The reference's class map pixels whose best logit leads its runner-up by
/// less than this are skipped: either class is a rounding away.
const TIE_MARGIN: f32 = 1e-3;

#[test]
#[serial]
fn test_26_sem_toy_is_the_references() {
    let (device, _memory) = guarded_performance_device();
    let policy = YoloSemanticSegmenterContractConfig::new(
        YoloGeneration::V26,
        YoloScaleConfig::new(0.5, 0.125, 1024),
    )
    .with_num_classes(10);
    let mut model: DensePredictionModel = policy.to_structure().init(&device);
    let tensors = read_ultralytics_tensors(&testdata!("yolo/toy_26_sem.pt")).unwrap();
    let loaded =
        load_yolo_semantic_segmenter_tensors(&mut model, &policy, tensors, Some(DType::F32))
            .expect("load the toy segmenter");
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
            .all(|n| n.ends_with(".num_batches_tracked") || n.contains(".aux_head.")),
        "unused: {:?}",
        loaded.unused
    );

    let fixture = ToyFixture::load(testdata!("yolo/toy_26_sem.safetensors"), &device);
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
    let set = dense.take(YOLO_SEMANTIC_CLASS_SET).unwrap();
    assert_eq!(set.strides, [[8, 8]]);
    let [logits]: [Tensor<4>; 1] = set.maps.try_into().unwrap();
    assert_io_close("logits", logits.clone(), fixture.io::<4>("logits"));

    // Each image's class map, through the op, against the reference
    // predictor's, but at its near ties.
    let want: Tensor<3> = fixture.io("class_map");
    let margin: Tensor<3> = fixture.io("class_map_margin");
    let [batch, classes, h, w] = logits.dims();
    let mut checked = 0;
    let frame = SourceFrame {
        input: [64, 96],
        content_offset: CONTENT_OFFSET,
        content_size: CONTENT_SIZE,
        size: SOURCE,
    };
    for b in 0..batch {
        let got = int_tensor_to_vec(&class_map(
            logits.clone().narrow(0, b, 1).reshape([classes, h, w]),
            &frame,
        ));
        let want = tensor_to_vec_as::<f32, 3>(&want.clone().narrow(0, b, 1));
        let margin = tensor_to_vec_as::<f32, 3>(&margin.clone().narrow(0, b, 1));
        for (p, ((&got, &want), &margin)) in got.iter().zip(&want).zip(&margin).enumerate() {
            if margin < TIE_MARGIN {
                continue;
            }
            assert_eq!(got, want as i64, "image {b}, pixel {p}");
            checked += 1;
        }
    }
    assert!(
        checked > batch * SOURCE[0] * SOURCE[1] * 9 / 10,
        "{checked} checked"
    );
}
