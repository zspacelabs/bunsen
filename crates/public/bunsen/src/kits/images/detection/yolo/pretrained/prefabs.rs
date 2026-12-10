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
    /// The `YOLO26` segmenters' mask coefficients per detection.
    const V26_MASK_COEFFICIENTS: usize = 32;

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

    /// A `YOLO11` detector of COCO's 80 classes at the scale `(depth, width,
    /// max_channels)`; at m, l and x (`nested`) every cross-stage block's
    /// units are nested aggregations.
    fn v11(
        depth: f64,
        width: f64,
        max_channels: usize,
        nested: bool,
    ) -> Self {
        Self::new(
            YoloGeneration::V11,
            YoloScaleConfig::new(depth, width, max_channels).with_nested_units(nested),
        )
    }

    /// The `yolo11n` prefab: `YOLO11` at depth 0.5, width 0.25.
    pub fn yolo11n() -> Self {
        Self::v11(0.5, 0.25, 1024, false)
    }

    /// The `yolo11s` prefab: `YOLO11` at depth 0.5, width 0.5.
    pub fn yolo11s() -> Self {
        Self::v11(0.5, 0.5, 1024, false)
    }

    /// The `yolo11m` prefab: `YOLO11` at depth 0.5, width 1, a cap of 512,
    /// every block's units nested.
    pub fn yolo11m() -> Self {
        Self::v11(0.5, 1.0, 512, true)
    }

    /// The `yolo11l` prefab: `YOLO11` at depth 1, width 1, a cap of 512,
    /// every block's units nested.
    pub fn yolo11l() -> Self {
        Self::v11(1.0, 1.0, 512, true)
    }

    /// The `yolo11x` prefab: `YOLO11` at depth 1, width 1.5, a cap of 512,
    /// every block's units nested.
    pub fn yolo11x() -> Self {
        Self::v11(1.0, 1.5, 512, true)
    }

    /// A `YOLO26` detector of COCO's 80 classes at the scale `(depth, width,
    /// max_channels)`, one bin; at m, l and x (`nested`) every backbone
    /// block's units are nested aggregations (the fusion's are at every
    /// scale).
    fn v26(
        depth: f64,
        width: f64,
        max_channels: usize,
        nested: bool,
    ) -> Self {
        Self::new(
            YoloGeneration::V26,
            YoloScaleConfig::new(depth, width, max_channels).with_nested_units(nested),
        )
        .with_bins(1)
    }

    /// The `yolo26n` prefab: `YOLO26` at depth 0.5, width 0.25.
    pub fn yolo26n() -> Self {
        Self::v26(0.5, 0.25, 1024, false)
    }

    /// The `yolo26s` prefab: `YOLO26` at depth 0.5, width 0.5.
    pub fn yolo26s() -> Self {
        Self::v26(0.5, 0.5, 1024, false)
    }

    /// The `yolo26m` prefab: `YOLO26` at depth 0.5, width 1, a cap of 512,
    /// every block's units nested.
    pub fn yolo26m() -> Self {
        Self::v26(0.5, 1.0, 512, true)
    }

    /// The `yolo26l` prefab: `YOLO26` at depth 1, width 1, a cap of 512,
    /// every block's units nested.
    pub fn yolo26l() -> Self {
        Self::v26(1.0, 1.0, 512, true)
    }

    /// The `yolo26x` prefab: `YOLO26` at depth 1, width 1.5, a cap of 512,
    /// every block's units nested.
    pub fn yolo26x() -> Self {
        Self::v26(1.0, 1.5, 512, true)
    }

    /// The `yolo26n-seg` prefab: `yolo26n` segmenting, 32 mask
    /// coefficients.
    pub fn yolo26n_seg() -> Self {
        Self::yolo26n().with_mask_coefficients(Some(Self::V26_MASK_COEFFICIENTS))
    }

    /// The `yolo26s-seg` prefab: `yolo26s` segmenting.
    pub fn yolo26s_seg() -> Self {
        Self::yolo26s().with_mask_coefficients(Some(Self::V26_MASK_COEFFICIENTS))
    }

    /// The `yolo26m-seg` prefab: `yolo26m` segmenting.
    pub fn yolo26m_seg() -> Self {
        Self::yolo26m().with_mask_coefficients(Some(Self::V26_MASK_COEFFICIENTS))
    }

    /// The `yolo26l-seg` prefab: `yolo26l` segmenting.
    pub fn yolo26l_seg() -> Self {
        Self::yolo26l().with_mask_coefficients(Some(Self::V26_MASK_COEFFICIENTS))
    }

    /// The `yolo26x-seg` prefab: `yolo26x` segmenting.
    pub fn yolo26x_seg() -> Self {
        Self::yolo26x().with_mask_coefficients(Some(Self::V26_MASK_COEFFICIENTS))
    }
}

impl Prefabs for YoloDetectorContractConfig {
    const PREFABS: PrefabTable<Self> = &[
        ("yolov8n", Self::yolov8n),
        ("yolov8s", Self::yolov8s),
        ("yolov8m", Self::yolov8m),
        ("yolov8l", Self::yolov8l),
        ("yolov8x", Self::yolov8x),
        ("yolo11n", Self::yolo11n),
        ("yolo11s", Self::yolo11s),
        ("yolo11m", Self::yolo11m),
        ("yolo11l", Self::yolo11l),
        ("yolo11x", Self::yolo11x),
        ("yolo26n", Self::yolo26n),
        ("yolo26s", Self::yolo26s),
        ("yolo26m", Self::yolo26m),
        ("yolo26l", Self::yolo26l),
        ("yolo26x", Self::yolo26x),
        ("yolo26n-seg", Self::yolo26n_seg),
        ("yolo26s-seg", Self::yolo26s_seg),
        ("yolo26m-seg", Self::yolo26m_seg),
        ("yolo26l-seg", Self::yolo26l_seg),
        ("yolo26x-seg", Self::yolo26x_seg),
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
    /// file, `SPEC.md` `[ys_det_layers]`, `[ys_det11_layers]`): the stem, the
    /// taps, the levels, and the box and class towers' widths (a depthwise
    /// class tower's after its first `1x1` block).
    #[test]
    fn test_prefab_tables_are_the_checkpoints() {
        let table: [CheckpointTable; 15] = [
            ("yolov8n", 16, [64, 128, 256], [64, 128, 256], [64, 80]),
            ("yolov8s", 32, [128, 256, 512], [128, 256, 512], [64, 128]),
            ("yolov8m", 48, [192, 384, 576], [192, 384, 576], [64, 192]),
            ("yolov8l", 64, [256, 512, 512], [256, 512, 512], [64, 256]),
            ("yolov8x", 80, [320, 640, 640], [320, 640, 640], [80, 320]),
            ("yolo11n", 16, [128, 128, 256], [64, 128, 256], [64, 80]),
            ("yolo11s", 32, [256, 256, 512], [128, 256, 512], [64, 128]),
            ("yolo11m", 64, [512, 512, 512], [256, 512, 512], [64, 256]),
            ("yolo11l", 64, [512, 512, 512], [256, 512, 512], [64, 256]),
            ("yolo11x", 96, [768, 768, 768], [384, 768, 768], [96, 384]),
            ("yolo26n", 16, [128, 128, 256], [64, 128, 256], [16, 80]),
            ("yolo26s", 32, [256, 256, 512], [128, 256, 512], [32, 128]),
            ("yolo26m", 64, [512, 512, 512], [256, 512, 512], [64, 256]),
            ("yolo26l", 64, [512, 512, 512], [256, 512, 512], [64, 256]),
            ("yolo26x", 96, [768, 768, 768], [384, 768, 768], [96, 384]),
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
            let depthwise = !name.starts_with("yolov8");
            let copies = if name.starts_with("yolo26") { 2 } else { 1 };
            let towers = structure.heads[0].as_towers().expect("towers");
            let lens: Vec<usize> = towers
                .sets
                .iter()
                .map(|set| set.towers[0].steps.len())
                .collect();
            let copy = vec![3, if depthwise { 5 } else { 3 }];
            assert_eq!(lens, copy.repeat(copies), "{name}");
            let width = |set: usize, step: usize| {
                let crate::blocks::maps::MapStep2dConfig::Conv(block) =
                    &towers.sets[set].towers[0].steps[step]
                else {
                    panic!("a conv");
                };
                crate::blocks::conv::ConvBlock2dMeta::out_channels(block)
            };
            let class_step = usize::from(depthwise);
            assert_eq!(
                [width(0, 0), width(1, class_step)],
                [box_width, class_width],
                "{name}"
            );
            let bins = if name.starts_with("yolo26") { 1 } else { 16 };
            assert_eq!(towers.out_channels()[0], vec![4 * bins; 3], "{name}");
        }
    }
}
