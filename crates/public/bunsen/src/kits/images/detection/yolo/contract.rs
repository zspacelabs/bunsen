// The YOLO detectors' policy: a generation's detection table at a scale,
// lowered to the generic dense model.

use alloc::{
    format,
    string::ToString,
    vec,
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
        maps::MapSeq2dConfig,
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
        yolo_backbone_table,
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
/// For `YOLO11`, three changes:
/// - **Backbone:** `YOLO11`'s classifier's conv net, its last stage ending in
///   the pooling aggregation and then the attention aggregation.
/// - **Fusion:** the cross-stage blocks' units are residual: narrow pairs
///   (nested aggregations at a scale that nests every block's units), and the
///   last block's nested at every scale; two units at depth 1, not three.
/// - **Class towers:** depthwise: a depthwise `3x3` conv block and a `1x1` conv
///   block to `k`, a depthwise conv block and a `1x1` conv block on `k`, the
///   plain conv to the classes.
///
/// Every conv block is a bias-free conv, a batch norm at `norm_eps` and a
/// `SiLU`.
#[derive(Config, Debug)]
pub struct YoloDetectorContractConfig {
    /// The generation: its detection table. `YOLOv8` and `YOLO11`, for now.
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
        if self.generation == YoloGeneration::V26 {
            return Err(BunsenError::unsupported(format!(
                "a {:?} detector: only YOLOv8's and YOLO11's detection tables are built",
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
        if self.scale.nested_units && self.generation == YoloGeneration::V8 {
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

        // Backbone: the classifier's stages, the last ending in the pooling
        // aggregation, then any attention aggregation.
        let (stem, rows, attention) = yolo_backbone_table(self.generation);
        let stem = c(stem);
        let (mut stages, widths) = layers.stages(&rows, scale, stem);
        let mut width = widths[3];
        stages[3].steps.push(layers.pooling_aggregation(width));
        if let Some((nominal, repeat)) = attention {
            width = c(nominal);
            stages[3]
                .steps
                .push(layers.attention_aggregation(width, scale.repeats(repeat)));
        }
        let backbone = ConvNetStructureConfig::new(
            MapSeq2dConfig::convs(vec![layers.conv([self.in_channels, stem], 3, 2)]),
            stages,
            ClassifierHeadConfig::new(width, 0),
        );
        let taps = [widths[1], widths[2], width];

        // Fusion: top-down to M and the finest level, bottom-up to the rest.
        // `YOLOv8`'s blocks are plain pairs, three at depth 1; `YOLO11`'s
        // residual, two, the last nested.
        let (unit, last_unit, repeat) = match self.generation {
            YoloGeneration::V8 => (YoloUnit::PlainPair, YoloUnit::PlainPair, 3),
            _ => (YoloUnit::NarrowPair.at(scale), YoloUnit::Nested, 2),
        };
        let n = scale.repeats(repeat);
        let fuse = |[r#in, out]: [usize; 2], kind: YoloUnit| {
            MapSeq2dConfig::new(vec![layers.aggregation([r#in, out], out / 2, n, kind)])
        };
        let up = |channels: [usize; 2]| {
            PyramidStepConfig::new(PyramidResampleConfig::Nearest(2), fuse(channels, unit))
        };
        let down = |[r#in, out]: [usize; 2], channels: [usize; 2], kind: YoloUnit| {
            PyramidStepConfig::new(
                PyramidResampleConfig::Steps(MapSeq2dConfig::convs(vec![layers.conv(
                    [r#in, out],
                    3,
                    2,
                )])),
                fuse(channels, kind),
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
                    vec![
                        down([l1, d0], [d0 + m, l2], unit),
                        down([l2, d1], [d1 + cc, l3], last_unit),
                    ],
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
                        .map(|&l| match self.generation {
                            YoloGeneration::V8 => layers.tower(l, class_width, self.num_classes),
                            _ => layers.depthwise_tower(l, class_width, self.num_classes),
                        })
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
        blocks::{
            images::{
                heads::PyramidTowerHeadMeta,
                models::dense_prediction::{
                    DensePredictionMeta,
                    DensePredictionModel,
                },
                pyramid::PyramidFusionMeta,
            },
            maps::{
                MapAggregate2dMeta,
                MapStep2dConfig,
            },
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

    /// `YOLO11` n, s, m and x: the fusion's fuse inputs, the levels, and the
    /// head's tower widths, as the release files have them (`SPEC.md`
    /// `[ys_det11_layers]`, `[ys_det11_head]`); the class towers depthwise.
    #[test]
    fn test_11_lowering() {
        // (depth, width, cap, nested); the fuse inputs of layers 13, 16 and
        // 22; the levels; the box and class tower widths.
        let cases = [
            (
                (0.5, 0.25, 1024, false),
                [384, 256, 384],
                [64, 128, 256],
                [64, 80],
            ),
            (
                (0.5, 0.5, 1024, false),
                [768, 512, 768],
                [128, 256, 512],
                [64, 128],
            ),
            (
                (0.5, 1.0, 512, true),
                [1024, 1024, 1024],
                [256, 512, 512],
                [64, 256],
            ),
            (
                (1.0, 1.5, 512, true),
                [1536, 1536, 1536],
                [384, 768, 768],
                [96, 384],
            ),
        ];
        for ((depth, width, cap, nested), fuse_in, levels, [b, k]) in cases {
            let what = format!("{depth} {width} {cap}");
            let config = YoloDetectorContractConfig::new(
                YoloGeneration::V11,
                YoloScaleConfig::new(depth, width, cap).with_nested_units(nested),
            );
            let structure = config.to_structure();
            assert_eq!(structure.fusion.out_channels(), levels, "{what}");
            let fuse_input = |pass: usize, step: usize| {
                let MapStep2dConfig::Aggregate(agg) =
                    &structure.fusion.passes[pass].steps[step].fuse.steps[0]
                else {
                    panic!("{what}: an aggregation")
                };
                agg.in_channels()
            };
            assert_eq!(
                [fuse_input(0, 0), fuse_input(0, 1), fuse_input(1, 1)],
                fuse_in,
                "{what}"
            );
            let conv = |set: usize, step: usize| {
                let MapStep2dConfig::Conv(block) = &structure.head.sets[set].towers[0].steps[step]
                else {
                    panic!("{what}: a conv block")
                };
                block.conv.clone()
            };
            assert_eq!(conv(0, 0).channels[1], b, "{what}: box towers");
            assert_eq!(structure.head.sets[1].towers[0].steps.len(), 5, "{what}");
            assert_eq!(conv(1, 0).groups, levels[0], "{what}: depthwise");
            assert_eq!(conv(1, 1).channels[1], k, "{what}: class towers");
        }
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
            .message_contains("YOLO11")
            .assert_err(
                &YoloDetectorContractConfig {
                    generation: YoloGeneration::V26,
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
