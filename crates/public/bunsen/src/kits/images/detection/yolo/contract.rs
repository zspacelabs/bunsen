// The YOLO detectors' policy: a generation's detection table at a scale,
// lowered to the generic dense model.

use alloc::{
    format,
    string::ToString,
    vec,
};

use burn::{
    config::Config,
    nn::conv::ConvTranspose2dConfig,
};

use crate::{
    blocks::{
        images::{
            heads::{
                PyramidMapHeadConfig,
                PyramidTowerHeadConfig,
                PyramidTowerSetConfig,
            },
            models::{
                classifier_head::ClassifierHeadConfig,
                conv_net::ConvNetStructureConfig,
                dense_prediction::{
                    DenseBackboneConfig,
                    DenseHeadConfig,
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

/// The name of a YOLO detector's suppression mode: its box and class sets,
/// selected by per-class suppression.
pub const YOLO_SUPPRESSION_MODE: &str = "suppression";

/// The name of a `YOLO26` detector's second box tower set: the copy trained
/// one-to-one, for top-k.
pub const YOLO_ONE_TO_ONE_BOX_SET: &str = "boxes_one_to_one";

/// The name of a `YOLO26` detector's second class tower set.
pub const YOLO_ONE_TO_ONE_CLASS_SET: &str = "classes_one_to_one";

/// The name of a `YOLO26` detector's top-k mode: its second tower sets,
/// selected by top-k (its default).
pub const YOLO_TOP_K_MODE: &str = "top-k";

/// The name of a YOLO segmenter's mask-coefficient tower set.
pub const YOLO_MASK_COEFFICIENT_SET: &str = "mask_coefficients";

/// The name of a `YOLO26` segmenter's second mask-coefficient tower set: the
/// copy trained one-to-one, for top-k.
pub const YOLO_ONE_TO_ONE_MASK_COEFFICIENT_SET: &str = "mask_coefficients_one_to_one";

/// The name of a YOLO segmenter's prototype map.
pub const YOLO_PROTOTYPE_SET: &str = "prototypes";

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
/// For `YOLO26`, `YOLO11`'s, with these changes:
/// - **Backbone:** the pooling aggregation's entry unactivated, its input added
///   to its output.
/// - **Fusion:** every cross-stage block's units nested, at every scale; the
///   last block one unit (not scaled): a narrow residual pair, then an
///   attention layer.
/// - **Head:** one bin (`bins` 1): the box towers emit the four distances
///   themselves
///   ([`BoxDistanceEncoding::Direct`](crate::ops::images::boxes::BoxDistanceEncoding::Direct)).
///   And two copies of the box and class towers: the first ([`YOLO_BOX_SET`],
///   [`YOLO_CLASS_SET`]) trained for suppression, the second
///   ([`YOLO_ONE_TO_ONE_BOX_SET`], [`YOLO_ONE_TO_ONE_CLASS_SET`]) for top-k.
///
/// A `YOLO26` segmenter (`mask_coefficients` set: `m` coefficients per
/// detection) adds:
/// - **Mask-coefficient towers**, two copies like the others
///   ([`YOLO_MASK_COEFFICIENT_SET`], [`YOLO_ONE_TO_ONE_MASK_COEFFICIENT_SET`]):
///   two `3x3` conv blocks to `max(c₁ / 4, m)`, a plain biased `1x1` conv to
///   `m`.
/// - **A prototype head** ([`YOLO_PROTOTYPE_SET`], a second head, width `p` the
///   nominal 256 scaled): the coarser levels each through a `1x1` conv block to
///   `c₁`, upsampled by nearest and added to the finest; a `3x3` conv block to
///   `p`, another on `p`; a biased transposed conv `2x2` stride 2; a `3x3` conv
///   block; a `1x1` conv block to `m`: the prototypes, at stride 4.
///
/// Every conv block is a bias-free conv, a batch norm at `norm_eps` and a
/// `SiLU`, but the noted unactivated ones.
#[derive(Config, Debug)]
pub struct YoloDetectorContractConfig {
    /// The generation: its detection table.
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

    /// The bins of each side's distance: 16 for `YOLOv8` and `YOLO11`; 1 for
    /// `YOLO26`, whose towers emit the distances themselves.
    #[config(default = 16)]
    pub bins: usize,

    /// A segmenter's mask coefficients per detection (32 for `YOLO26`'s):
    /// with them, mask-coefficient towers and a prototype head. `None` for a
    /// detector.
    #[config(default = "None")]
    pub mask_coefficients: Option<usize>,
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
    /// for a scale of no width, no depth or no cap, nested units, no classes,
    /// no bins or no mask coefficients; masks on a generation before `YOLO26`
    /// (their prototype branch is not lowered yet) are `Unsupported`; as the
    /// structure's validation.
    pub fn try_to_dense(&self) -> BunsenResult<DensePredictionConfig> {
        const OWNER: &str = "YoloDetectorContractConfig";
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
        let v26 = self.generation == YoloGeneration::V26;
        if let Some(m) = self.mask_coefficients {
            if m == 0 {
                return Err(ConstraintError::zero_or_empty(OWNER, "mask_coefficients").into());
            }
            if !v26 {
                return Err(BunsenError::unsupported(format!(
                    "masks on {:?}: only YOLO26's prototype branch is lowered",
                    self.generation
                )));
            }
        }
        if v26 != (self.bins == 1) {
            return Err(ConstraintError::custom(
                OWNER,
                "bins",
                format!(
                    "{} bins on {:?}: YOLO26 emits its distances directly (1), the others bin them",
                    self.bins, self.generation
                ),
            )
            .into());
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
        stages[3]
            .steps
            .push(layers.pooling_aggregation(width, !v26, v26));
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
        // residual, two, the last nested; `YOLO26`'s nested, two, the last
        // one pair-then-attention unit.
        let n = |repeat: usize| scale.repeats(repeat);
        let (unit, last) = match self.generation {
            YoloGeneration::V8 => ((YoloUnit::PlainPair, n(3)), (YoloUnit::PlainPair, n(3))),
            YoloGeneration::V11 => (
                (YoloUnit::NarrowPair.at(scale), n(2)),
                (YoloUnit::Nested, n(2)),
            ),
            YoloGeneration::V26 => ((YoloUnit::Nested, n(2)), (YoloUnit::PairThenAttention, 1)),
        };
        let fuse = |[r#in, out]: [usize; 2], (kind, units): (YoloUnit, usize)| {
            MapSeq2dConfig::new(vec![layers.aggregation([r#in, out], out / 2, units, kind)])
        };
        let up = |channels: [usize; 2]| {
            PyramidStepConfig::new(PyramidResampleConfig::Nearest(2), fuse(channels, unit))
        };
        let down = |[r#in, out]: [usize; 2], channels: [usize; 2], kind: (YoloUnit, usize)| {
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
                        down([l2, d1], [d1 + cc, l3], last),
                    ],
                ),
            ],
        );

        // Head.
        let levels = [l1, l2, l3];
        let box_width = 16.max(l1 / 4).max(4 * self.bins);
        let class_width = l1.max(self.num_classes.min(100));
        let box_towers = |name: &str| {
            PyramidTowerSetConfig::new(
                name.to_string(),
                levels
                    .iter()
                    .map(|&l| layers.tower(l, box_width, 4 * self.bins))
                    .collect(),
            )
        };
        let class_towers = |name: &str| {
            PyramidTowerSetConfig::new(
                name.to_string(),
                levels
                    .iter()
                    .map(|&l| match self.generation {
                        YoloGeneration::V8 => layers.tower(l, class_width, self.num_classes),
                        _ => layers.depthwise_tower(l, class_width, self.num_classes),
                    })
                    .collect(),
            )
        };
        let mut sets = vec![box_towers(YOLO_BOX_SET), class_towers(YOLO_CLASS_SET)];
        if v26 {
            sets.push(box_towers(YOLO_ONE_TO_ONE_BOX_SET));
            sets.push(class_towers(YOLO_ONE_TO_ONE_CLASS_SET));
        }
        let mut heads = vec![];
        if let Some(m) = self.mask_coefficients {
            let mask_width = (l1 / 4).max(m);
            let mask_towers = |name: &str| {
                PyramidTowerSetConfig::new(
                    name.to_string(),
                    levels
                        .iter()
                        .map(|&l| layers.tower(l, mask_width, m))
                        .collect(),
                )
            };
            sets.push(mask_towers(YOLO_MASK_COEFFICIENT_SET));
            sets.push(mask_towers(YOLO_ONE_TO_ONE_MASK_COEFFICIENT_SET));
            let p = c(256);
            let convs = |blocks: &[([usize; 2], usize)]| {
                MapSeq2dConfig::convs(
                    blocks
                        .iter()
                        .map(|&(channels, kernel)| layers.conv(channels, kernel, 1))
                        .collect(),
                )
            };
            heads.push(DenseHeadConfig::Map(
                PyramidMapHeadConfig::new(
                    YOLO_PROTOTYPE_SET.to_string(),
                    levels.to_vec(),
                    vec![convs(&[([l2, l1], 1)]), convs(&[([l3, l1], 1)])],
                    convs(&[([l1, p], 3), ([p, p], 3)]),
                )
                .with_upsample(Some(PyramidResampleConfig::Transposed(
                    ConvTranspose2dConfig::new([p, p], [2, 2]).with_stride([2, 2]),
                )))
                .with_post(Some(convs(&[([p, p], 3), ([p, m], 1)]))),
            ));
        }
        heads.insert(
            0,
            DenseHeadConfig::Towers(PyramidTowerHeadConfig::new(levels.to_vec(), sets)),
        );

        let structure = DensePredictionConfig::new(
            DenseBackboneConfig::ConvNet(backbone),
            Self::TAPS.to_vec(),
            fusion,
            heads,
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
                MapAggregateEntryConfig,
                MapSeq2dMeta,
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
            structure.heads[0]
                .as_towers()
                .expect("towers")
                .out_channels(),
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
                let MapStep2dConfig::Conv(block) =
                    &structure.heads[0].as_towers().expect("towers").sets[set].towers[0].steps
                        [step]
                else {
                    panic!("{what}: a conv block")
                };
                block.conv.clone()
            };
            assert_eq!(conv(0, 0).channels[1], b, "{what}: box towers");
            assert_eq!(
                structure.heads[0].as_towers().expect("towers").sets[1].towers[0]
                    .steps
                    .len(),
                5,
                "{what}"
            );
            assert_eq!(conv(1, 0).groups, levels[0], "{what}: depthwise");
            assert_eq!(conv(1, 1).channels[1], k, "{what}: class towers");
        }
    }

    /// `YOLO26` n, s, m and x: the fusion's fuse inputs, the levels, the box
    /// towers (one bin: 4 channels) and class towers, both copies, as the
    /// release files have them (`SPEC.md` `[ys_det26_layers]`,
    /// `[ys_det26_head]`); the pooling aggregation a residual around an
    /// unactivated entry; the last fusion block one pair-then-attention unit.
    #[test]
    fn test_26_lowering() {
        let cases = [
            (
                (0.5, 0.25, 1024, false),
                [384, 256, 384],
                [64, 128, 256],
                [16, 80],
            ),
            (
                (0.5, 0.5, 1024, false),
                [768, 512, 768],
                [128, 256, 512],
                [32, 128],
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
                YoloGeneration::V26,
                YoloScaleConfig::new(depth, width, cap).with_nested_units(nested),
            )
            .with_bins(1);
            let structure = config.to_structure();
            assert_eq!(structure.fusion.out_channels(), levels, "{what}");
            let fuse = |pass: usize, step: usize| {
                let MapStep2dConfig::Aggregate(agg) =
                    &structure.fusion.passes[pass].steps[step].fuse.steps[0]
                else {
                    panic!("{what}: an aggregation")
                };
                agg.clone()
            };
            assert_eq!(
                [
                    fuse(0, 0).in_channels(),
                    fuse(0, 1).in_channels(),
                    fuse(1, 1).in_channels()
                ],
                fuse_in,
                "{what}"
            );
            assert!(
                matches!(fuse(0, 0).chain.steps[0], MapStep2dConfig::Aggregate(_)),
                "{what}: the fusion's blocks nested"
            );
            assert_eq!(fuse(1, 1).chain.steps.len(), 1, "{what}: one last unit");
            let DenseBackboneConfig::ConvNet(net) = &structure.backbone;
            let MapStep2dConfig::Residual(pool) = &net.stages[3].steps[2] else {
                panic!("{what}: a residual pooling aggregation")
            };
            let MapStep2dConfig::Aggregate(pool) = &pool.path.steps[0] else {
                panic!("{what}: an aggregation inside")
            };
            let MapAggregateEntryConfig::Whole(entry) = &pool.entry else {
                panic!("{what}: a whole entry")
            };
            assert!(entry.act.is_none(), "{what}: an unactivated entry");
            assert_eq!(
                structure.heads[0].as_towers().expect("towers").sets.len(),
                4,
                "{what}: two copies"
            );
            let conv = |set: usize, step: usize| {
                let MapStep2dConfig::Conv(block) =
                    &structure.heads[0].as_towers().expect("towers").sets[set].towers[0].steps
                        [step]
                else {
                    panic!("{what}: a conv block")
                };
                block.conv.clone()
            };
            for copy in [0, 2] {
                assert_eq!(conv(copy, 0).channels[1], b, "{what}: box towers");
                assert_eq!(conv(copy, 2).channels[1], 4, "{what}: one bin");
                assert_eq!(conv(copy + 1, 1).channels[1], k, "{what}: class towers");
            }
        }
    }

    /// A `YOLO26` segmenter at each released size: the mask-coefficient
    /// towers (two copies) and the prototype head at the release files'
    /// widths, the prototypes at stride 4.
    #[test]
    fn test_26_seg_lowering() {
        // (size, mask-coefficient tower width, prototype width), as the
        // release files hold them.
        let cases = [
            (YoloDetectorContractConfig::yolo26n(), 32, 64),
            (YoloDetectorContractConfig::yolo26s(), 32, 128),
            (YoloDetectorContractConfig::yolo26m(), 64, 256),
            (YoloDetectorContractConfig::yolo26l(), 64, 256),
            (YoloDetectorContractConfig::yolo26x(), 96, 384),
        ];
        for (config, mask_width, p) in cases {
            let what = format!("{:?}", config.scale);
            let structure = config.with_mask_coefficients(Some(32)).to_structure();
            let levels = structure.fusion.out_channels();
            assert_eq!(
                structure.set_names(),
                vec![
                    YOLO_BOX_SET,
                    YOLO_CLASS_SET,
                    YOLO_ONE_TO_ONE_BOX_SET,
                    YOLO_ONE_TO_ONE_CLASS_SET,
                    YOLO_MASK_COEFFICIENT_SET,
                    YOLO_ONE_TO_ONE_MASK_COEFFICIENT_SET,
                    YOLO_PROTOTYPE_SET,
                ],
                "{what}"
            );
            assert_eq!(structure.set_strides()[6], vec![[4, 4]], "{what}");
            let towers = structure.heads[0].as_towers().expect("towers");
            for set in [4, 5] {
                let tower = &towers.sets[set].towers[0];
                let MapStep2dConfig::Conv(first) = &tower.steps[0] else {
                    panic!("{what}: a conv block")
                };
                assert_eq!(first.conv.channels, [levels[0], mask_width], "{what}");
                assert_eq!(tower.out_channels_for(levels[0]), 32, "{what}");
            }
            let map = structure.heads[1].as_map().expect("a map head");
            let convs = |seq: &MapSeq2dConfig| -> Vec<([usize; 2], usize)> {
                seq.steps
                    .iter()
                    .map(|step| {
                        let MapStep2dConfig::Conv(block) = step else {
                            panic!("{what}: a conv block")
                        };
                        (block.conv.channels, block.conv.kernel_size[0])
                    })
                    .collect()
            };
            assert_eq!(
                convs(&map.merge[0]),
                vec![([levels[1], levels[0]], 1)],
                "{what}"
            );
            assert_eq!(
                convs(&map.merge[1]),
                vec![([levels[2], levels[0]], 1)],
                "{what}"
            );
            assert_eq!(
                convs(&map.pre),
                vec![([levels[0], p], 3), ([p, p], 3)],
                "{what}"
            );
            let Some(PyramidResampleConfig::Transposed(up)) = &map.upsample else {
                panic!("{what}: a transposed conv")
            };
            assert_eq!(
                (up.channels, up.kernel_size, up.bias),
                ([p, p], [2, 2], true)
            );
            assert_eq!(
                convs(map.post.as_ref().unwrap()),
                vec![([p, p], 3), ([p, 32], 1)],
                "{what}"
            );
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
        // YOLO26 emits its distances directly; the others bin them.
        ErrorMatcher::illegal()
            .constraint("YoloDetectorContractConfig", "bins")
            .assert_err(
                &YoloDetectorContractConfig {
                    generation: YoloGeneration::V26,
                    ..v8()
                }
                .try_to_dense(),
            );
        ErrorMatcher::illegal()
            .constraint("YoloDetectorContractConfig", "bins")
            .assert_err(&v8().with_bins(1).try_to_dense());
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
        // Masks: only YOLO26's prototype branch is lowered; never zero.
        ErrorMatcher::unsupported()
            .message_contains("only YOLO26")
            .assert_err(&v8().with_mask_coefficients(Some(32)).try_to_dense());
        ErrorMatcher::illegal()
            .constraint("YoloDetectorContractConfig", "mask_coefficients")
            .assert_err(
                &YoloDetectorContractConfig::yolo26n()
                    .with_mask_coefficients(Some(0))
                    .try_to_dense(),
            );
    }
}
