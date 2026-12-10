//! # YOLO depth estimator prefabs

use crate::{
    data::pretrained::{
        PrefabTable,
        Prefabs,
    },
    kits::images::{
        depth::yolo::YoloDepthEstimatorContractConfig,
        support::ultralytics::{
            YoloGeneration,
            YoloScaleConfig,
        },
    },
};

impl YoloDepthEstimatorContractConfig {
    /// A `YOLO26` depth estimator at the scale `(depth, width,
    /// max_channels)`, its head 256 wide; at m, l and x (`nested`) every
    /// backbone block's units are nested aggregations (the fusion's are at
    /// every scale).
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

    /// The `yolo26n-depth` prefab: `YOLO26` at depth 0.5, width 0.25.
    pub fn yolo26n_depth() -> Self {
        Self::v26(0.5, 0.25, 1024, false)
    }

    /// The `yolo26s-depth` prefab: `YOLO26` at depth 0.5, width 0.5.
    pub fn yolo26s_depth() -> Self {
        Self::v26(0.5, 0.5, 1024, false)
    }

    /// The `yolo26m-depth` prefab: `YOLO26` at depth 0.5, width 1, a cap of
    /// 512, every block's units nested.
    pub fn yolo26m_depth() -> Self {
        Self::v26(0.5, 1.0, 512, true)
    }

    /// The `yolo26l-depth` prefab: `YOLO26` at depth 1, width 1, a cap of
    /// 512, every block's units nested.
    pub fn yolo26l_depth() -> Self {
        Self::v26(1.0, 1.0, 512, true)
    }

    /// The `yolo26x-depth` prefab: `YOLO26` at depth 1, width 1.5, a cap of
    /// 512, every block's units nested.
    pub fn yolo26x_depth() -> Self {
        Self::v26(1.0, 1.5, 512, true)
    }
}

impl Prefabs for YoloDepthEstimatorContractConfig {
    const PREFABS: PrefabTable<Self> = &[
        ("yolo26n-depth", Self::yolo26n_depth),
        ("yolo26s-depth", Self::yolo26s_depth),
        ("yolo26m-depth", Self::yolo26m_depth),
        ("yolo26l-depth", Self::yolo26l_depth),
        ("yolo26x-depth", Self::yolo26x_depth),
    ];
    const PREFAB_TABLE: &'static str = "yolo-depth";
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
    /// file, `SPEC.md` `[ys_depth26_graph]`): the stem, the taps, the levels
    /// the head's laterals read, and one channel out.
    #[test]
    fn test_prefab_tables_are_the_checkpoints() {
        let table: [(&str, usize, [usize; 3], [usize; 3]); 5] = [
            ("yolo26n-depth", 16, [128, 128, 256], [64, 128, 256]),
            ("yolo26s-depth", 32, [256, 256, 512], [128, 256, 512]),
            ("yolo26m-depth", 64, [512, 512, 512], [256, 512, 512]),
            ("yolo26l-depth", 64, [512, 512, 512], [256, 512, 512]),
            ("yolo26x-depth", 96, [768, 768, 768], [384, 768, 768]),
        ];
        for (name, stem, taps, levels) in table {
            let structure = YoloDepthEstimatorContractConfig::expect_prefab(name).to_structure();
            let DenseBackboneConfig::ConvNet(net) = &structure.backbone;
            assert_eq!(net.stem.out_channels(), Some(stem), "{name}");
            assert_eq!(structure.fusion.in_channels(), taps.to_vec(), "{name}");
            assert_eq!(structure.fusion.out_channels(), levels.to_vec(), "{name}");
            let head = structure.heads[0].as_map().expect("a map head");
            assert_eq!(head.in_channels(), levels.to_vec(), "{name}");
            assert_eq!(head.out_channels(), 1, "{name}");
            assert_eq!(head.upsample_factor(), [2, 2], "{name}");
        }
    }
}
