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

    /// A `YOLO11` classifier of 1000 classes at the scale `(depth, width,
    /// max_channels)`, its units all nested aggregations when `nested` (the
    /// sizes m, l and x).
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

    /// The `yolo11n-cls` prefab: `YOLO11` at depth 0.5, width 0.25.
    pub fn yolo11n_cls() -> Self {
        Self::v11(0.5, 0.25, 1024, false)
    }

    /// The `yolo11s-cls` prefab: `YOLO11` at depth 0.5, width 0.5.
    pub fn yolo11s_cls() -> Self {
        Self::v11(0.5, 0.5, 1024, false)
    }

    /// The `yolo11m-cls` prefab: `YOLO11` at depth 0.5, width 1, a cap of
    /// 512, nested units.
    pub fn yolo11m_cls() -> Self {
        Self::v11(0.5, 1.0, 512, true)
    }

    /// The `yolo11l-cls` prefab: `YOLO11` at depth 1, width 1, a cap of 512,
    /// nested units.
    pub fn yolo11l_cls() -> Self {
        Self::v11(1.0, 1.0, 512, true)
    }

    /// The `yolo11x-cls` prefab: `YOLO11` at depth 1, width 1.5, a cap of
    /// 512, nested units.
    pub fn yolo11x_cls() -> Self {
        Self::v11(1.0, 1.5, 512, true)
    }

    /// `YOLO26` at a `YOLO11` prefab's scale: the same table and sizes.
    fn v26(v11: Self) -> Self {
        Self {
            generation: YoloGeneration::V26,
            ..v11
        }
    }

    /// The `yolo26n-cls` prefab: `YOLO26` at depth 0.5, width 0.25.
    pub fn yolo26n_cls() -> Self {
        Self::v26(Self::yolo11n_cls())
    }

    /// The `yolo26s-cls` prefab: `YOLO26` at depth 0.5, width 0.5.
    pub fn yolo26s_cls() -> Self {
        Self::v26(Self::yolo11s_cls())
    }

    /// The `yolo26m-cls` prefab: `YOLO26` at depth 0.5, width 1, a cap of
    /// 512, nested units.
    pub fn yolo26m_cls() -> Self {
        Self::v26(Self::yolo11m_cls())
    }

    /// The `yolo26l-cls` prefab: `YOLO26` at depth 1, width 1, a cap of 512,
    /// nested units.
    pub fn yolo26l_cls() -> Self {
        Self::v26(Self::yolo11l_cls())
    }

    /// The `yolo26x-cls` prefab: `YOLO26` at depth 1, width 1.5, a cap of
    /// 512, nested units.
    pub fn yolo26x_cls() -> Self {
        Self::v26(Self::yolo11x_cls())
    }
}

impl Prefabs for YoloClassifierContractConfig {
    const PREFABS: PrefabTable<Self> = &[
        ("yolov8n-cls", Self::yolov8n_cls),
        ("yolov8s-cls", Self::yolov8s_cls),
        ("yolov8m-cls", Self::yolov8m_cls),
        ("yolov8l-cls", Self::yolov8l_cls),
        ("yolov8x-cls", Self::yolov8x_cls),
        ("yolo11n-cls", Self::yolo11n_cls),
        ("yolo11s-cls", Self::yolo11s_cls),
        ("yolo11m-cls", Self::yolo11m_cls),
        ("yolo11l-cls", Self::yolo11l_cls),
        ("yolo11x-cls", Self::yolo11x_cls),
        ("yolo26n-cls", Self::yolo26n_cls),
        ("yolo26s-cls", Self::yolo26s_cls),
        ("yolo26m-cls", Self::yolo26m_cls),
        ("yolo26l-cls", Self::yolo26l_cls),
        ("yolo26x-cls", Self::yolo26x_cls),
    ];
    const PREFAB_TABLE: &'static str = "yolo-cls";
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;
    use crate::blocks::{
        conv::ConvBlock2dMeta,
        maps::{
            MapSeq2dMeta,
            MapStep2dConfig,
            MapStep2dMeta,
        },
    };

    /// A stage as the probe of a checkpoint lists it: its strided conv's
    /// width, its cross-stage block's width and units, and whether they are
    /// nested aggregations.
    type Stage = (usize, usize, usize, bool);

    /// A prefab's name, stem width, stages, and attention aggregation's
    /// width and layers.
    type CheckpointTable = (&'static str, usize, [Stage; 4], Option<(usize, usize)>);

    /// Each prefab's widths and units are the released checkpoint's (as the
    /// probe of each file lists them; `SPEC.md` `[ys_cls_layers]`).
    #[test]
    fn test_prefab_tables_are_the_checkpoints() {
        let (f, t) = (false, true);
        let checkpoints: [CheckpointTable; 15] = [
            (
                "yolov8n-cls",
                16,
                [
                    (32, 32, 1, f),
                    (64, 64, 2, f),
                    (128, 128, 2, f),
                    (256, 256, 1, f),
                ],
                None,
            ),
            (
                "yolov8s-cls",
                32,
                [
                    (64, 64, 1, f),
                    (128, 128, 2, f),
                    (256, 256, 2, f),
                    (512, 512, 1, f),
                ],
                None,
            ),
            (
                "yolov8m-cls",
                48,
                [
                    (96, 96, 2, f),
                    (192, 192, 4, f),
                    (384, 384, 4, f),
                    (768, 768, 2, f),
                ],
                None,
            ),
            (
                "yolov8l-cls",
                64,
                [
                    (128, 128, 3, f),
                    (256, 256, 6, f),
                    (512, 512, 6, f),
                    (1024, 1024, 3, f),
                ],
                None,
            ),
            (
                "yolov8x-cls",
                80,
                [
                    (160, 160, 3, f),
                    (320, 320, 6, f),
                    (640, 640, 6, f),
                    (1280, 1280, 3, f),
                ],
                None,
            ),
            (
                "yolo11n-cls",
                16,
                [
                    (32, 64, 1, f),
                    (64, 128, 1, f),
                    (128, 128, 1, t),
                    (256, 256, 1, t),
                ],
                Some((256, 1)),
            ),
            (
                "yolo11s-cls",
                32,
                [
                    (64, 128, 1, f),
                    (128, 256, 1, f),
                    (256, 256, 1, t),
                    (512, 512, 1, t),
                ],
                Some((512, 1)),
            ),
            (
                "yolo11m-cls",
                64,
                [
                    (128, 256, 1, t),
                    (256, 512, 1, t),
                    (512, 512, 1, t),
                    (512, 512, 1, t),
                ],
                Some((512, 1)),
            ),
            (
                "yolo11l-cls",
                64,
                [
                    (128, 256, 2, t),
                    (256, 512, 2, t),
                    (512, 512, 2, t),
                    (512, 512, 2, t),
                ],
                Some((512, 2)),
            ),
            (
                "yolo11x-cls",
                96,
                [
                    (192, 384, 2, t),
                    (384, 768, 2, t),
                    (768, 768, 2, t),
                    (768, 768, 2, t),
                ],
                Some((768, 2)),
            ),
            (
                "yolo26n-cls",
                16,
                [
                    (32, 64, 1, f),
                    (64, 128, 1, f),
                    (128, 128, 1, t),
                    (256, 256, 1, t),
                ],
                Some((256, 1)),
            ),
            (
                "yolo26s-cls",
                32,
                [
                    (64, 128, 1, f),
                    (128, 256, 1, f),
                    (256, 256, 1, t),
                    (512, 512, 1, t),
                ],
                Some((512, 1)),
            ),
            (
                "yolo26m-cls",
                64,
                [
                    (128, 256, 1, t),
                    (256, 512, 1, t),
                    (512, 512, 1, t),
                    (512, 512, 1, t),
                ],
                Some((512, 1)),
            ),
            (
                "yolo26l-cls",
                64,
                [
                    (128, 256, 2, t),
                    (256, 512, 2, t),
                    (512, 512, 2, t),
                    (512, 512, 2, t),
                ],
                Some((512, 2)),
            ),
            (
                "yolo26x-cls",
                96,
                [
                    (192, 384, 2, t),
                    (384, 768, 2, t),
                    (768, 768, 2, t),
                    (768, 768, 2, t),
                ],
                Some((768, 2)),
            ),
        ];
        assert_eq!(
            YoloClassifierContractConfig::prefab_names(),
            checkpoints.map(|(name, ..)| name)
        );
        let aggregate = |step: &MapStep2dConfig| match step {
            MapStep2dConfig::Aggregate(agg) => agg.clone(),
            _ => panic!("an aggregation"),
        };
        for (name, stem, stages, attention) in checkpoints {
            let structure = YoloClassifierContractConfig::expect_prefab(name)
                .try_to_conv_net()
                .unwrap();
            assert_eq!(structure.stem.out_channels(), Some(stem), "{name}");
            let got: Vec<Stage> = structure
                .stages
                .iter()
                .map(|stage| {
                    let block = aggregate(&stage.steps[1]);
                    let nested = matches!(block.chain.steps[0], MapStep2dConfig::Aggregate(_));
                    (
                        stage.steps[0].out_channels_for(0),
                        block.fuse.out_channels(),
                        block.chain.steps.len(),
                        nested,
                    )
                })
                .collect();
            assert_eq!(got, stages, "{name}");
            let last = structure.stages.last().unwrap();
            let got_attention = last.steps.get(2).map(|step| {
                let agg = aggregate(step);
                (agg.fuse.out_channels(), agg.chain.steps.len() / 2)
            });
            assert_eq!(got_attention, attention, "{name}");
        }
    }
}
