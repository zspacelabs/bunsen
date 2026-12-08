//! # YOLO classifier prefabs

use crate::{
    data::pretrained::{
        PrefabTable,
        Prefabs,
    },
    kits::images::classification::yolo::{
        YoloClassifierContractConfig,
        YoloGeneration,
        YoloScaleConfig,
    },
};

impl YoloClassifierContractConfig {
    /// A `YOLOv8` classifier of 1000 classes at the scale `(depth, width,
    /// max_channels)`.
    fn v8(
        depth: f64,
        width: f64,
        max_channels: usize,
    ) -> Self {
        Self::new(
            YoloGeneration::V8,
            YoloScaleConfig::new(depth, width, max_channels),
        )
    }

    /// The `yolov8n-cls` prefab: `YOLOv8` at depth 0.33, width 0.25.
    pub fn yolov8n_cls() -> Self {
        Self::v8(0.33, 0.25, 1024)
    }

    /// The `yolov8s-cls` prefab: `YOLOv8` at depth 0.33, width 0.5.
    pub fn yolov8s_cls() -> Self {
        Self::v8(0.33, 0.5, 1024)
    }

    /// The `yolov8m-cls` prefab: `YOLOv8` at depth 0.67, width 0.75.
    pub fn yolov8m_cls() -> Self {
        Self::v8(0.67, 0.75, 1024)
    }

    /// The `yolov8l-cls` prefab: `YOLOv8` at depth 1, width 1.
    pub fn yolov8l_cls() -> Self {
        Self::v8(1.0, 1.0, 1024)
    }

    /// The `yolov8x-cls` prefab: `YOLOv8` at depth 1, width 1.25.
    pub fn yolov8x_cls() -> Self {
        Self::v8(1.0, 1.25, 1024)
    }
}

impl Prefabs for YoloClassifierContractConfig {
    const PREFABS: PrefabTable<Self> = &[
        ("yolov8n-cls", Self::yolov8n_cls),
        ("yolov8s-cls", Self::yolov8s_cls),
        ("yolov8m-cls", Self::yolov8m_cls),
        ("yolov8l-cls", Self::yolov8l_cls),
        ("yolov8x-cls", Self::yolov8x_cls),
    ];
    const PREFAB_TABLE: &'static str = "yolo-cls";
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;
    use crate::blocks::maps::{
        MapSeq2dMeta,
        MapStep2dConfig,
    };

    /// A prefab's name, stem width, and each stage's width and units.
    type CheckpointTable = (&'static str, usize, [(usize, usize); 4]);

    /// Each prefab's stem width, and each stage's width and units, are the
    /// released checkpoint's (as the probe of each file lists them).
    #[test]
    fn test_prefab_tables_are_the_checkpoints() {
        let checkpoints: [CheckpointTable; 5] = [
            ("yolov8n-cls", 16, [(32, 1), (64, 2), (128, 2), (256, 1)]),
            ("yolov8s-cls", 32, [(64, 1), (128, 2), (256, 2), (512, 1)]),
            ("yolov8m-cls", 48, [(96, 2), (192, 4), (384, 4), (768, 2)]),
            ("yolov8l-cls", 64, [(128, 3), (256, 6), (512, 6), (1024, 3)]),
            ("yolov8x-cls", 80, [(160, 3), (320, 6), (640, 6), (1280, 3)]),
        ];
        assert_eq!(
            YoloClassifierContractConfig::prefab_names(),
            checkpoints.map(|(name, ..)| name)
        );
        for (name, stem, stages) in checkpoints {
            let structure = YoloClassifierContractConfig::expect_prefab(name)
                .try_to_conv_net()
                .unwrap();
            assert_eq!(structure.stem.out_channels(), Some(stem), "{name}");
            let got: Vec<(usize, usize)> = structure
                .stages
                .iter()
                .map(|stage| {
                    let MapStep2dConfig::Aggregate(agg) = &stage.steps[1] else {
                        panic!("{name}: an aggregation");
                    };
                    (stage.out_channels().unwrap(), agg.chain.steps.len())
                })
                .collect();
            assert_eq!(got, stages, "{name}");
        }
    }
}
