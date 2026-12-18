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
                PyramidCollapseStepConfig,
                PyramidMapHeadConfig,
                PyramidMapStageConfig,
                PyramidTowerHeadConfig,
                PyramidTowerSetConfig,
            },
            models::dense_prediction::{
                DenseBackboneConfig,
                DenseHeadConfig,
                DensePredictionStructureConfig,
            },
            pyramid::PyramidResampleConfig,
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
    kits::images::support::{
        card::{
            DetectionMaskSets,
            ImageDetectionCard,
            ImageDetectionMode,
        },
        yolo::{
            YOLO_TAPS,
            YoloBody,
            YoloGeneration,
            YoloLayers,
            YoloScaleConfig,
        },
    },
    ops::images::boxes::{
        BoxDecodeConfig,
        BoxDistanceEncoding,
        BoxSelectionConfig,
        BoxSelectionMode,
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
/// ([`DensePredictionStructureConfig`]).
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
    /// The card's detection modes for this geometry, at the reference's
    /// prediction defaults (confidence 0.25, overlap 0.5, at most 1000
    /// detections):
    /// - `YOLOv8` and `YOLO11`: [`YOLO_SUPPRESSION_MODE`], the box and class
    ///   sets decoded from their bins, suppressed per class;
    /// - `YOLO26`: [`YOLO_TOP_K_MODE`] by default, the second copy's sets
    ///   (trained one-to-one) selected by top-k, its 1000 best pairs; then
    ///   [`YOLO_SUPPRESSION_MODE`] on the first copy. Both decode their
    ///   distances directly.
    ///
    /// A segmenter's modes make masks too: each from its own copy's
    /// mask-coefficient set over the [`YOLO_PROTOTYPE_SET`].
    pub fn detection_card(&self) -> ImageDetectionCard {
        let decode = BoxDecodeConfig::new(match self.bins {
            1 => BoxDistanceEncoding::Direct,
            bins => BoxDistanceEncoding::Binned(bins),
        });
        let masks = |coefficients: &str| {
            self.mask_coefficients.map(|_| DetectionMaskSets {
                coefficients: coefficients.into(),
                prototypes: YOLO_PROTOTYPE_SET.into(),
            })
        };
        let suppression = ImageDetectionMode {
            name: YOLO_SUPPRESSION_MODE.into(),
            box_set: YOLO_BOX_SET.into(),
            class_set: YOLO_CLASS_SET.into(),
            decode: decode.clone(),
            selection: BoxSelectionConfig::new(),
            masks: masks(YOLO_MASK_COEFFICIENT_SET),
        };
        match self.generation {
            YoloGeneration::V26 => ImageDetectionCard {
                modes: vec![
                    ImageDetectionMode {
                        name: YOLO_TOP_K_MODE.into(),
                        box_set: YOLO_ONE_TO_ONE_BOX_SET.into(),
                        class_set: YOLO_ONE_TO_ONE_CLASS_SET.into(),
                        decode,
                        selection: BoxSelectionConfig::new().with_mode(BoxSelectionMode::TopK),
                        masks: masks(YOLO_ONE_TO_ONE_MASK_COEFFICIENT_SET),
                    },
                    suppression,
                ],
            },
            _ => ImageDetectionCard::single(suppression),
        }
    }
}

impl ToStructureConfig for YoloDetectorContractConfig {
    type Structure = DensePredictionStructureConfig;

    /// The dense model's structure.
    ///
    /// # Errors
    ///
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
    /// generation without a detection table yet; [`Constraint`](crate::errors::BunsenErrorCategory::Constraint)
    /// for a scale of no width, no depth or no cap, nested units, no classes,
    /// no bins or no mask coefficients; masks on a generation before `YOLO26`
    /// (their prototype branch is not lowered yet) are `Unsupported`; as the
    /// structure's validation.
    ///
    /// Each error but the policy's own constraints, which name it, comes under
    /// a frame naming the policy.
    fn try_to_structure(&self) -> BunsenResult<DensePredictionStructureConfig> {
        const OWNER: &str = "YoloDetectorContractConfig";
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
                ))
                .context(OWNER));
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
        let YoloBody {
            backbone,
            fusion,
            levels,
        } = layers
            .try_body(OWNER, self.generation, scale, self.in_channels, true)
            .context(OWNER)?;
        let [l1, l2, l3] = levels;

        // Head.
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
                    vec![
                        PyramidCollapseStepConfig::new(
                            convs(&[([l2, l1], 1)]),
                            PyramidResampleConfig::nearest(2),
                        ),
                        PyramidCollapseStepConfig::new(
                            convs(&[([l3, l1], 1)]),
                            PyramidResampleConfig::nearest(4),
                        ),
                    ],
                )
                .with_pre(Some(convs(&[([l1, p], 3), ([p, p], 3)])))
                .with_stages(vec![PyramidMapStageConfig::new(
                    PyramidResampleConfig::Transposed(
                        ConvTranspose2dConfig::new([p, p], [2, 2]).with_stride([2, 2]),
                    ),
                    convs(&[([p, p], 3), ([p, m], 1)]),
                )]),
            ));
        }
        heads.insert(
            0,
            DenseHeadConfig::Towers(PyramidTowerHeadConfig::new(levels.to_vec(), sets)),
        );

        let structure = DensePredictionStructureConfig::new(
            DenseBackboneConfig::ConvNet(backbone),
            YOLO_TAPS.to_vec(),
            fusion,
            heads,
        );
        structure.try_validate().context(OWNER)?;
        Ok(structure)
    }
}

#[cfg(test)]
mod tests {
    use num_rational::Ratio;

    use super::*;
    use crate::{
        blocks::{
            images::{
                heads::{
                    PyramidMapHeadMeta,
                    PyramidTowerHeadMeta,
                },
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
        data::catalog::build_geometry,
        errors::testing::ErrorMatcher,
        support::testing::{
            cpu_device,
            expect_variant,
        },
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
        assert_eq!(
            structure.fusion.try_out_channels().unwrap(),
            vec![64, 128, 256]
        );
        assert_eq!(
            structure.try_level_strides().unwrap(),
            [8, 16, 32].map(|s| [Ratio::from(s); 2])
        );
        assert_eq!(structure.input_multiple(), [32, 32]);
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
            assert_eq!(
                structure.fusion.try_out_channels().unwrap(),
                levels,
                "{what}"
            );
            let fuse_input = |pass: usize, step: usize| {
                let fuse = &structure.fusion.passes[pass].steps[step].fuse;
                expect_variant!(
                    let MapStep2dConfig::Aggregate(agg) = &fuse.steps[0],
                    "{what}: an aggregation",
                );
                agg.in_channels()
            };
            assert_eq!(
                [fuse_input(0, 0), fuse_input(0, 1), fuse_input(1, 1)],
                fuse_in,
                "{what}"
            );
            let conv = |set: usize, step: usize| {
                let tower = &structure.heads[0].as_towers().expect("towers").sets[set].towers[0];
                expect_variant!(
                    let MapStep2dConfig::Conv(block) = &tower.steps[step],
                    "{what}: a conv block",
                );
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
            assert_eq!(
                structure.fusion.try_out_channels().unwrap(),
                levels,
                "{what}"
            );
            let fuse = |pass: usize, step: usize| {
                let fuse = &structure.fusion.passes[pass].steps[step].fuse;
                expect_variant!(
                    let MapStep2dConfig::Aggregate(agg) = &fuse.steps[0],
                    "{what}: an aggregation",
                );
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
            expect_variant!(
                let DenseBackboneConfig::ConvNet(net) = &structure.backbone,
                "{what}: a conv net backbone",
            );
            expect_variant!(
                let MapStep2dConfig::Residual(pool) = &net.stages[3].steps[2],
                "{what}: a residual pooling aggregation",
            );
            expect_variant!(
                let MapStep2dConfig::Aggregate(pool) = &pool.path.steps[0],
                "{what}: an aggregation inside",
            );
            expect_variant!(
                let MapAggregateEntryConfig::Whole(entry) = &pool.entry,
                "{what}: a whole entry",
            );
            assert!(entry.act.is_none(), "{what}: an unactivated entry");
            assert_eq!(
                structure.heads[0].as_towers().expect("towers").sets.len(),
                4,
                "{what}: two copies"
            );
            let conv = |set: usize, step: usize| {
                let tower = &structure.heads[0].as_towers().expect("towers").sets[set].towers[0];
                expect_variant!(
                    let MapStep2dConfig::Conv(block) = &tower.steps[step],
                    "{what}: a conv block",
                );
                block.conv.clone()
            };
            for copy in [0, 2] {
                assert_eq!(conv(copy, 0).channels[1], b, "{what}: box towers");
                assert_eq!(conv(copy, 2).channels[1], 4, "{what}: one bin");
                assert_eq!(conv(copy + 1, 1).channels[1], k, "{what}: class towers");
            }
        }
    }

    /// Each `YOLO26` segmenter the catalog has: the mask-coefficient
    /// towers (two copies) and the prototype head at the release files'
    /// widths, the prototypes at stride 4.
    #[test]
    fn test_26_seg_lowering() {
        // (size, mask-coefficient tower width, prototype width), as the
        // release files hold them.
        let cases = [
            ("yolo26n-seg", 32, 64),
            ("yolo26s-seg", 32, 128),
            ("yolo26m-seg", 64, 256),
            ("yolo26l-seg", 64, 256),
            ("yolo26x-seg", 96, 384),
        ];
        for (what, mask_width, p) in cases {
            let structure =
                build_geometry::<YoloDetectorContractConfig>(&format!("ultralytics/{what}"))
                    .unwrap()
                    .to_structure();
            let levels = structure.fusion.try_out_channels().unwrap();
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
            assert_eq!(
                structure.try_set_strides().unwrap()[6],
                vec![[Ratio::from(4); 2]],
                "{what}"
            );
            let towers = structure.heads[0].as_towers().expect("towers");
            for set in [4, 5] {
                let tower = &towers.sets[set].towers[0];
                expect_variant!(
                    let MapStep2dConfig::Conv(first) = &tower.steps[0],
                    "{what}: a conv block",
                );
                assert_eq!(first.conv.channels, [levels[0], mask_width], "{what}");
                assert_eq!(tower.out_channels_for(levels[0]), 32, "{what}");
            }
            let map = structure.heads[1].as_map().expect("a map head");
            let convs = |seq: &MapSeq2dConfig| -> Vec<([usize; 2], usize)> {
                seq.steps
                    .iter()
                    .map(|step| {
                        expect_variant!(
                            let MapStep2dConfig::Conv(block) = step,
                            "{what}: a conv block",
                        );
                        (block.conv.channels, block.conv.kernel_size[0])
                    })
                    .collect()
            };
            assert_eq!(
                convs(&map.collapse[0].refine),
                vec![([levels[1], levels[0]], 1)],
                "{what}"
            );
            assert_eq!(
                convs(&map.collapse[1].refine),
                vec![([levels[2], levels[0]], 1)],
                "{what}"
            );
            assert_eq!(
                map.collapse_resample_metas()
                    .iter()
                    .map(|r| r.upsample_factor())
                    .collect::<Vec<_>>(),
                vec![Some([2, 2]), Some([4, 4])],
                "{what}"
            );
            assert_eq!(
                convs(map.pre.as_ref().unwrap()),
                vec![([levels[0], p], 3), ([p, p], 3)],
                "{what}"
            );
            expect_variant!(
                let [stage] = map.stages.as_slice(),
                "{what}: one stage",
            );
            expect_variant!(
                let PyramidResampleConfig::Transposed(up) = &stage.resample,
                "{what}: a transposed conv",
            );
            assert_eq!(
                (up.channels, up.kernel_size, up.bias),
                ([p, p], [2, 2], true)
            );
            assert_eq!(
                convs(&stage.refine),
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
        ErrorMatcher::constraint()
            .constraint_on("YoloDetectorContractConfig", "bins")
            .assert_err(
                &YoloDetectorContractConfig {
                    generation: YoloGeneration::V26,
                    ..v8()
                }
                .try_to_structure(),
            );
        ErrorMatcher::constraint()
            .constraint_on("YoloDetectorContractConfig", "bins")
            .assert_err(&v8().with_bins(1).try_to_structure());
        ErrorMatcher::constraint()
            .constraint_on("YoloDetectorContractConfig", "num_classes")
            .assert_err(&v8().with_num_classes(0).try_to_structure());
        ErrorMatcher::constraint()
            .constraint_on("YoloDetectorContractConfig", "bins")
            .assert_err(&v8().with_bins(0).try_to_structure());
        ErrorMatcher::constraint()
            .constraint_on("YoloDetectorContractConfig", "scale")
            .assert_err(
                &YoloDetectorContractConfig {
                    scale: YoloScaleConfig::new(0.33, 0.25, 1024).with_nested_units(true),
                    ..v8()
                }
                .try_to_structure(),
            );
        // Masks: only YOLO26's prototype branch is lowered; never zero.
        ErrorMatcher::unsupported()
            .message_contains("only YOLO26")
            .assert_err(&v8().with_mask_coefficients(Some(32)).try_to_structure());
        ErrorMatcher::constraint()
            .constraint_on("YoloDetectorContractConfig", "mask_coefficients")
            .assert_err(
                &build_geometry::<YoloDetectorContractConfig>("ultralytics/yolo26n")
                    .unwrap()
                    .with_mask_coefficients(Some(0))
                    .try_to_structure(),
            );
    }
}
