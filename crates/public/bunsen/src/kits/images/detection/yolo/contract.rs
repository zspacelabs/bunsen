// The YOLO detectors' policy: a generation's detection table at a scale,
// lowered to the generic dense model.

use alloc::{
    format,
    string::ToString,
    vec,
    vec::Vec,
};

use burn::config::Config;

use crate::{
    blocks::{
        images::{
            heads::{
                PyramidTowerHeadConfig,
                PyramidTowerSetConfig,
            },
            models::{
                classifier_head::ClassifierHeadConfig,
                conv_net::ConvNetStructureConfig,
                dense_prediction::{
                    DenseBackboneConfig,
                    DensePredictionConfig,
                },
            },
            pyramid::{
                PyramidDirection,
                PyramidFusionConfig,
                PyramidPassConfig,
                PyramidResampleConfig,
                PyramidStepConfig,
            },
        },
        maps::{
            MapSeq2dConfig,
            MapStep2dConfig,
        },
    },
    burner::module::ToStructureConfig,
    errors::{
        BunsenError,
        BunsenResult,
        ConstraintError,
        ResultContext,
    },
    kits::images::support::ultralytics::{
        YoloGeneration,
        YoloLayers,
        YoloScaleConfig,
        YoloUnit,
    },
};

/// The name of a YOLO detector's box tower set.
pub const YOLO_BOX_SET: &str = "boxes";

/// The name of a YOLO detector's class tower set.
pub const YOLO_CLASS_SET: &str = "classes";

/// A YOLO object detector's policy: its generation's detection table at a
/// scale, lowering to the generic dense model's structure
/// ([`DensePredictionConfig`]).
///
/// The model, for `YOLOv8`:
/// - **Backbone:** the conv net of `YOLOv8`'s classifier (a strided `3x3` stem,
///   four stages of a strided `3x3` conv block and a cross-stage aggregation of
///   wide residual pairs), headless, its last stage ending in a pooling
///   aggregation (a whole entry to half the width, three chained `5x5` max
///   pools, every map kept, a `1x1` fuse). Tapped at its last three stages
///   (strides 8, 16, 32).
/// - **Fusion:** a top-down pass (a nearest `x2` upsample, a concat before the
///   tap, a cross-stage aggregation of plain pairs, nominal widths 512 and
///   256), then a bottom-up pass (a strided `3x3` conv block, a concat before
///   the top-down level, an aggregation, nominal widths 512 and 1024). A plain
///   pair is two `3x3` conv blocks without the residual add.
/// - **Head:** per level, a box tower (two `3x3` conv blocks to `b`, a plain
///   biased `1x1` conv to `4 · bins`) and a class tower (two to `k`, a plain
///   conv to the classes), where `b = max(16, c₁ / 4, 4 · bins)` and `k =
///   max(c₁, min(classes, 100))` for the finest level's width `c₁`.
///
/// Every conv block is a bias-free conv, a batch norm at `norm_eps` and a
/// `SiLU`.
#[derive(Config, Debug)]
pub struct YoloDetectorContractConfig {
    /// The generation: its detection table. `YOLOv8` only, for now.
    pub generation: YoloGeneration,

    /// The size.
    pub scale: YoloScaleConfig,

    /// The classes.
    #[config(default = 80)]
    pub num_classes: usize,

    /// The image channels.
    #[config(default = 3)]
    pub in_channels: usize,

    /// The batch norms' epsilon.
    #[config(default = 1e-3)]
    pub norm_eps: f64,

    /// The bins of each side's distance.
    #[config(default = 16)]
    pub bins: usize,
}

/// `YOLOv8`'s backbone stages, in nominal widths: each stage's strided
/// conv, its cross-stage block's width and repeat.
const V8_STAGES: [(usize, usize, usize); 4] =
    [(128, 128, 3), (256, 256, 6), (512, 512, 6), (1024, 1024, 3)];

impl YoloDetectorContractConfig {
    /// The backbone's feature maps the fusion reads: its last three stages'
    /// outputs (the stem's is map 0).
    pub const TAPS: [usize; 3] = [2, 3, 4];

    /// The dense model's structure.
    ///
    /// # Errors
    ///
    /// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for a
    /// generation without a detection table yet; [`Illegal`](crate::errors::BunsenErrorKind::Illegal)
    /// for a scale of no width, no depth or no cap, nested units, no classes
    /// or no bins; as the structure's validation.
    pub fn try_to_dense(&self) -> BunsenResult<DensePredictionConfig> {
        const OWNER: &str = "YoloDetectorContractConfig";
        if self.generation != YoloGeneration::V8 {
            return Err(BunsenError::unsupported(format!(
                "a {:?} detector: only YOLOv8's detection table is built",
                self.generation
            )));
        }
        if !(self.scale.width > 0.0 && self.scale.depth > 0.0) || self.scale.max_channels == 0 {
            return Err(ConstraintError::custom(
                OWNER,
                "scale",
                "a depth and width multiple above 0, and a cap",
            )
            .into());
        }
        if self.scale.nested_units {
            return Err(ConstraintError::custom(
                OWNER,
                "scale",
                "nested units on YOLOv8, whose cross-stage blocks have none",
            )
            .into());
        }
        if self.num_classes == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "num_classes").into());
        }
        if self.bins == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "bins").into());
        }
        let layers = YoloLayers {
            norm_eps: self.norm_eps,
        };
        let scale = &self.scale;
        let c = |nominal: usize| scale.channels(nominal);

        // Backbone.
        let stem = c(64);
        let mut width = stem;
        let mut stages: Vec<MapSeq2dConfig> = V8_STAGES
            .iter()
            .map(|&(conv, block, repeat)| {
                let (conv, block) = (c(conv), c(block));
                let steps = vec![
                    MapStep2dConfig::Conv(layers.conv([width, conv], 3, 2)),
                    layers.aggregation(
                        [conv, block],
                        block / 2,
                        scale.repeats(repeat),
                        YoloUnit::WidePair,
                    ),
                ];
                width = block;
                MapSeq2dConfig::new(steps)
            })
            .collect();
        stages[3].steps.push(layers.pooling_aggregation(width));
        let backbone = ConvNetStructureConfig::new(
            MapSeq2dConfig::convs(vec![layers.conv([self.in_channels, stem], 3, 2)]),
            stages,
            ClassifierHeadConfig::new(width, 0),
        );
        let taps = [c(256), c(512), c(1024)];

        // Fusion: top-down to M and the finest level, bottom-up to the rest.
        let n = scale.repeats(3);
        let fuse = |[r#in, out]: [usize; 2]| {
            MapSeq2dConfig::new(vec![layers.aggregation(
                [r#in, out],
                out / 2,
                n,
                YoloUnit::PlainPair,
            )])
        };
        let up = |channels: [usize; 2]| {
            PyramidStepConfig::new(PyramidResampleConfig::Nearest(2), fuse(channels))
        };
        let down = |[r#in, out]: [usize; 2], channels: [usize; 2]| {
            PyramidStepConfig::new(
                PyramidResampleConfig::Steps(MapSeq2dConfig::convs(vec![layers.conv(
                    [r#in, out],
                    3,
                    2,
                )])),
                fuse(channels),
            )
        };
        let [a, b, cc] = taps;
        let (m, l1, l2, l3) = (c(512), c(256), c(512), c(1024));
        let (d0, d1) = (c(256), c(512));
        let fusion = PyramidFusionConfig::new(
            taps.to_vec(),
            vec![
                PyramidPassConfig::new(
                    PyramidDirection::TopDown,
                    vec![up([cc + b, m]), up([m + a, l1])],
                ),
                PyramidPassConfig::new(
                    PyramidDirection::BottomUp,
                    vec![down([l1, d0], [d0 + m, l2]), down([l2, d1], [d1 + cc, l3])],
                ),
            ],
        );

        // Head.
        let levels = [l1, l2, l3];
        let box_width = 16.max(l1 / 4).max(4 * self.bins);
        let class_width = l1.max(self.num_classes.min(100));
        let head = PyramidTowerHeadConfig::new(
            levels.to_vec(),
            vec![
                PyramidTowerSetConfig::new(
                    YOLO_BOX_SET.to_string(),
                    levels
                        .iter()
                        .map(|&l| layers.tower(l, box_width, 4 * self.bins))
                        .collect(),
                ),
                PyramidTowerSetConfig::new(
                    YOLO_CLASS_SET.to_string(),
                    levels
                        .iter()
                        .map(|&l| layers.tower(l, class_width, self.num_classes))
                        .collect(),
                ),
            ],
        );

        let structure = DensePredictionConfig::new(
            DenseBackboneConfig::ConvNet(backbone),
            Self::TAPS.to_vec(),
            fusion,
            head,
        );
        structure.try_validate()?;
        Ok(structure)
    }
}

impl ToStructureConfig for YoloDetectorContractConfig {
    type Structure = DensePredictionConfig;

    /// The dense model ([`try_to_dense`](Self::try_to_dense)).
    ///
    /// # Errors
    ///
    /// As [`try_to_dense`](Self::try_to_dense), under a frame naming the
    /// policy.
    fn try_to_structure(&self) -> BunsenResult<DensePredictionConfig> {
        self.try_to_dense().context("YoloDetectorContractConfig")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        blocks::images::{
            heads::PyramidTowerHeadMeta,
            models::dense_prediction::{
                DensePredictionMeta,
                DensePredictionModel,
            },
            pyramid::PyramidFusionMeta,
        },
        burner::module::ModuleInit,
        errors::testing::ErrorMatcher,
        support::testing::cpu_device,
    };

    /// `YOLOv8` n: taps 64, 128, 256 at strides 8, 16, 32; levels 64, 128,
    /// 256; box towers 64 wide to 64 bins, class towers 80 wide to 80
    /// classes (`SPEC.md` `[ys_det_layers]`).
    #[test]
    fn test_v8n_lowering() {
        let config = YoloDetectorContractConfig::new(
            YoloGeneration::V8,
            YoloScaleConfig::new(0.33, 0.25, 1024),
        );
        let structure = config.to_structure();
        assert_eq!(structure.fusion.in_channels(), vec![64, 128, 256]);
        assert_eq!(structure.fusion.out_channels(), vec![64, 128, 256]);
        assert_eq!(structure.level_strides(), vec![[8, 8], [16, 16], [32, 32]]);
        assert_eq!(
            structure.head.out_channels(),
            vec![vec![64; 3], vec![80; 3]]
        );
        let model: DensePredictionModel = structure.init(&cpu_device());
        assert_eq!(model.set_names(), vec![YOLO_BOX_SET, YOLO_CLASS_SET]);
    }

    #[test]
    fn test_refusals() {
        let v8 = || {
            YoloDetectorContractConfig::new(
                YoloGeneration::V8,
                YoloScaleConfig::new(0.33, 0.25, 1024),
            )
        };
        ErrorMatcher::unsupported()
            .message_contains("YOLOv8")
            .assert_err(
                &YoloDetectorContractConfig {
                    generation: YoloGeneration::V11,
                    ..v8()
                }
                .try_to_dense(),
            );
        ErrorMatcher::illegal()
            .constraint("YoloDetectorContractConfig", "num_classes")
            .assert_err(&v8().with_num_classes(0).try_to_dense());
        ErrorMatcher::illegal()
            .constraint("YoloDetectorContractConfig", "bins")
            .assert_err(&v8().with_bins(0).try_to_dense());
        ErrorMatcher::illegal()
            .constraint("YoloDetectorContractConfig", "scale")
            .assert_err(
                &YoloDetectorContractConfig {
                    scale: YoloScaleConfig::new(0.33, 0.25, 1024).with_nested_units(true),
                    ..v8()
                }
                .try_to_dense(),
            );
    }
}
