//! # YOLO semantic segmenter prefabs

use crate::{
    data::pretrained::{
        PrefabTable,
        Prefabs,
    },
    kits::images::{
        segmentation::yolo::YoloSemanticSegmenterContractConfig,
        support::ultralytics::{
            YoloGeneration,
            YoloScaleConfig,
        },
    },
};

impl YoloSemanticSegmenterContractConfig {
    /// A `YOLO26` semantic segmenter of Cityscapes' 19 classes at the scale
    /// `(depth, width, max_channels)`; at m, l and x (`nested`) every backbone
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
    }

    /// The `yolo26n-sem` prefab: `YOLO26` at depth 0.5, width 0.25.
    pub fn yolo26n_sem() -> Self {
        Self::v26(0.5, 0.25, 1024, false)
    }

    /// The `yolo26s-sem` prefab: `YOLO26` at depth 0.5, width 0.5.
    pub fn yolo26s_sem() -> Self {
        Self::v26(0.5, 0.5, 1024, false)
    }

    /// The `yolo26m-sem` prefab: `YOLO26` at depth 0.5, width 1, a cap of
    /// 512, every block's units nested.
    pub fn yolo26m_sem() -> Self {
        Self::v26(0.5, 1.0, 512, true)
    }

    /// The `yolo26l-sem` prefab: `YOLO26` at depth 1, width 1, a cap of 512,
    /// every block's units nested.
    pub fn yolo26l_sem() -> Self {
        Self::v26(1.0, 1.0, 512, true)
    }

    /// The `yolo26x-sem` prefab: `YOLO26` at depth 1, width 1.5, a cap of
    /// 512, every block's units nested.
    pub fn yolo26x_sem() -> Self {
        Self::v26(1.0, 1.5, 512, true)
    }
}

impl Prefabs for YoloSemanticSegmenterContractConfig {
    const PREFABS: PrefabTable<Self> = &[
        ("yolo26n-sem", Self::yolo26n_sem),
        ("yolo26s-sem", Self::yolo26s_sem),
        ("yolo26m-sem", Self::yolo26m_sem),
        ("yolo26l-sem", Self::yolo26l_sem),
        ("yolo26x-sem", Self::yolo26x_sem),
    ];
    const PREFAB_TABLE: &'static str = "yolo-sem";
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        blocks::{
            images::{
                heads::PyramidMapHeadMeta,
                models::dense_prediction::DenseBackboneConfig,
                pyramid::PyramidFusionMeta,
            },
            maps::MapSeq2dMeta,
        },
        burner::module::ToStructureConfig,
    };

    /// Each prefab's widths are the released checkpoint's (the probe of each
    /// file, `SPEC.md` `[ys_sem26_graph]`): the stem, the taps, the levels
    /// (the finest the class head's width, the middle the auxiliary head's
    /// input), and 19 logits.
    #[test]
    fn test_prefab_tables_are_the_checkpoints() {
        let table: [(&str, usize, [usize; 3], [usize; 3]); 5] = [
            ("yolo26n-sem", 16, [128, 128, 256], [64, 128, 256]),
            ("yolo26s-sem", 32, [256, 256, 512], [128, 256, 512]),
            ("yolo26m-sem", 64, [512, 512, 512], [256, 512, 512]),
            ("yolo26l-sem", 64, [512, 512, 512], [256, 512, 512]),
            ("yolo26x-sem", 96, [768, 768, 768], [384, 768, 768]),
        ];
        for (name, stem, taps, levels) in table {
            let structure = YoloSemanticSegmenterContractConfig::expect_prefab(name).to_structure();
            let DenseBackboneConfig::ConvNet(net) = &structure.backbone;
            assert_eq!(net.stem.out_channels(), Some(stem), "{name}");
            assert_eq!(structure.fusion.in_channels(), taps.to_vec(), "{name}");
            assert_eq!(structure.fusion.out_channels(), levels.to_vec(), "{name}");
            let head = structure.heads[0].as_map().expect("a map head");
            assert_eq!(head.out_channels(), 19, "{name}");
        }
    }
}
