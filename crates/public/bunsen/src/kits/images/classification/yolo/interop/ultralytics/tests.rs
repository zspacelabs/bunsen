use super::*;
use crate::{
    burner::module::testing::assert_rekeys,
    data::catalog::build_geometry,
    kits::images::classification::yolo::YoloClassifierContractConfig,
};

/// `ultralytics/yolov8n-cls`'s geometry, as the catalog states it.
fn yolov8n_cls() -> YoloClassifierContractConfig {
    build_geometry("ultralytics/yolov8n-cls").unwrap()
}

/// Every kind of name in a `YOLOv8` classifier lands on the conv net's path:
/// the stem, a stage's strided conv, its aggregation's entry, fuse and
/// pairs, the head; the counters are dropped.
#[test]
fn test_v8_rekey() {
    assert_rekeys(
        &yolo_classifier_rekey(&yolov8n_cls()).unwrap(),
        [
            ("model.0.conv.weight", "stem.steps.0.conv.weight"),
            ("model.0.bn.bias", "stem.steps.0.norm.bias"),
            ("model.7.conv.weight", "stages.3.steps.0.conv.weight"),
            (
                "model.2.cv1.conv.weight",
                "stages.0.steps.1.entry.conv.weight",
            ),
            (
                "model.6.cv2.bn.running_var",
                "stages.2.steps.1.fuse.norm.running_var",
            ),
            (
                "model.8.m.0.cv1.conv.weight",
                "stages.3.steps.1.chain.steps.0.path.steps.0.conv.weight",
            ),
            (
                "model.4.m.1.cv2.bn.weight",
                "stages.1.steps.1.chain.steps.1.path.steps.1.norm.weight",
            ),
            ("model.9.conv.bn.weight", "pre_pool.steps.0.norm.weight"),
            ("model.9.linear.bias", "head.fc.bias"),
        ],
    );
    assert_eq!(
        yolo_classifier_rekey(&yolov8n_cls())
            .unwrap()
            .apply("model.2.m.0.cv1.bn.num_batches_tracked"),
        None
    );
}
