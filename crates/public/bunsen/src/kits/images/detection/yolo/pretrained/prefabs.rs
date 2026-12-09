//! # YOLO detector prefabs

use crate::{
    data::pretrained::{
        PrefabTable,
        Prefabs,
    },
    kits::images::{
        detection::yolo::YoloDetectorContractConfig,
        support::ultralytics::{
            YoloGeneration,
            YoloScaleConfig,
        },
    },
};

impl YoloDetectorContractConfig {
    /// A `YOLOv8` detector of COCO's 80 classes at the scale `(depth,
    /// width, max_channels)`.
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

    /// The `yolov8n` prefab: `YOLOv8` at depth 0.33, width 0.25.
    pub fn yolov8n() -> Self {
        Self::v8(0.33, 0.25, 1024)
    }

    /// The `yolov8s` prefab: `YOLOv8` at depth 0.33, width 0.5.
    pub fn yolov8s() -> Self {
        Self::v8(0.33, 0.5, 1024)
    }

    /// The `yolov8m` prefab: `YOLOv8` at depth 0.67, width 0.75, a cap of
    /// 768.
    pub fn yolov8m() -> Self {
        Self::v8(0.67, 0.75, 768)
    }

    /// The `yolov8l` prefab: `YOLOv8` at depth 1, width 1, a cap of 512.
    pub fn yolov8l() -> Self {
        Self::v8(1.0, 1.0, 512)
    }

    /// The `yolov8x` prefab: `YOLOv8` at depth 1, width 1.25, a cap of 512.
    pub fn yolov8x() -> Self {
        Self::v8(1.0, 1.25, 512)
    }
}

impl Prefabs for YoloDetectorContractConfig {
    const PREFABS: PrefabTable<Self> = &[
        ("yolov8n", Self::yolov8n),
        ("yolov8s", Self::yolov8s),
        ("yolov8m", Self::yolov8m),
        ("yolov8l", Self::yolov8l),
        ("yolov8x", Self::yolov8x),
    ];
    const PREFAB_TABLE: &'static str = "yolo";
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;
    use crate::{
        blocks::images::{
            heads::PyramidTowerHeadMeta,
            models::dense_prediction::DenseBackboneConfig,
            pyramid::PyramidFusionMeta,
        },
        burner::module::ToStructureConfig,
    };

    /// A prefab's name, stem width, taps, levels, and box and class tower
    /// widths.
    type CheckpointTable = (&'static str, usize, [usize; 3], [usize; 3], [usize; 2]);

    /// Each prefab's widths are the released checkpoint's (the probe of each
    /// file, `SPEC.md` `[ys_det_layers]`): the stem, the taps, the levels,
    /// and the box and class towers' widths.
    #[test]
    fn test_prefab_tables_are_the_checkpoints() {
        let table: [CheckpointTable; 5] = [
            ("yolov8n", 16, [64, 128, 256], [64, 128, 256], [64, 80]),
            ("yolov8s", 32, [128, 256, 512], [128, 256, 512], [64, 128]),
            ("yolov8m", 48, [192, 384, 576], [192, 384, 576], [64, 192]),
            ("yolov8l", 64, [256, 512, 512], [256, 512, 512], [64, 256]),
            ("yolov8x", 80, [320, 640, 640], [320, 640, 640], [80, 320]),
        ];
        for (name, stem, taps, levels, [box_width, class_width]) in table {
            let structure = YoloDetectorContractConfig::expect_prefab(name).to_structure();
            let DenseBackboneConfig::ConvNet(net) = &structure.backbone;
            assert_eq!(
                crate::blocks::maps::MapSeq2dMeta::out_channels(&net.stem),
                Some(stem),
                "{name}"
            );
            assert_eq!(structure.fusion.in_channels(), taps.to_vec(), "{name}");
            assert_eq!(structure.fusion.out_channels(), levels.to_vec(), "{name}");
            let towers: Vec<usize> = structure
                .head
                .sets
                .iter()
                .map(|set| {
                    crate::blocks::maps::MapSeq2dMeta::out_channels(&set.towers[0])
                        .map(|_| set.towers[0].steps.len())
                        .unwrap_or(0)
                })
                .collect();
            assert_eq!(towers, vec![3, 3], "{name}");
            let widths: Vec<usize> = structure
                .head
                .sets
                .iter()
                .map(|set| {
                    let crate::blocks::maps::MapStep2dConfig::Conv(first) = &set.towers[0].steps[0]
                    else {
                        panic!("a conv");
                    };
                    crate::blocks::conv::ConvBlock2dMeta::out_channels(first)
                })
                .collect();
            assert_eq!(widths, vec![box_width, class_width], "{name}");
            assert_eq!(structure.head.out_channels()[0], vec![64; 3], "{name}");
        }
    }
}
