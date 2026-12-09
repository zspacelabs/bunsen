// The YOLO classifiers' policy: a generation's layer table at a scale, lowered
// to the generic conv net.

use alloc::{
    vec,
    vec::Vec,
};

use burn::{
    config::Config,
    nn::{
        BatchNormConfig,
        PaddingConfig2d,
        conv::Conv2dConfig,
    },
};

use crate::{
    blocks::{
        activation::BunsenActivationConfig,
        conv::ConvBlock2dConfig,
        images::{
            attention::SpatialSelfAttentionConfig,
            models::{
                classifier_head::ClassifierHeadConfig,
                conv_net::ConvNetStructureConfig,
            },
        },
        maps::{
            MapAggregate2dConfig,
            MapAggregateEntryConfig,
            MapAggregateKeep,
            MapAggregateOrder,
            MapAggregateProjectionsConfig,
            MapResidual2dConfig,
            MapSeq2dConfig,
            MapStep2dConfig,
        },
    },
    burner::module::ToStructureConfig,
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
    },
};

/// Which generation's layer table a YOLO classifier is built from.
#[derive(Config, Debug, Copy, PartialEq, Eq)]
pub enum YoloGeneration {
    /// `YOLOv8`: a stem conv, then four stages of a strided conv and a
    /// cross-stage block of wide residual pairs (repeats `3, 6, 6, 3`,
    /// nominal widths `128, 256, 512, 1024` on a 64-wide stem).
    V8,

    /// `YOLO11`: the same stem and strided convs (`128, 256, 512, 1024`);
    /// each stage's cross-stage block (nominal widths `256, 512, 512, 1024`,
    /// repeats 2) of narrow residual pairs in the first two stages (hidden a
    /// quarter of the block's width) and nested aggregations in the last two
    /// (hidden a half); and, after the last stage's block, an attention
    /// aggregation (nominal width 1024, repeat 2).
    V11,

    /// `YOLO26`: `YOLO11`'s classification table, unchanged (its released
    /// classifiers have `YOLO11`'s layers, arguments and tensor layout).
    V26,
}

/// A YOLO model's size: the multiples its generation's nominal depths and
/// widths are scaled by, and the cap on a nominal width.
#[derive(Config, Debug, Copy, PartialEq)]
pub struct YoloScaleConfig {
    /// The depth multiple: a block of nominal repeat `n > 1` has
    /// `max(round(n · depth), 1)` units, rounding ties to even; a block of 1
    /// has 1.
    pub depth: f64,

    /// The width multiple: a layer of nominal width `c` has
    /// `ceil(min(c, max_channels) · width / 8) · 8` channels.
    pub width: f64,

    /// The cap on a nominal width, before the multiple.
    pub max_channels: usize,

    /// Whether every cross-stage block's units are nested aggregations: the
    /// rule of `YOLO11`'s and `YOLO26`'s sizes m, l and x. Otherwise only the
    /// blocks whose table entry asks for them are. `YOLOv8` has none.
    #[config(default = false)]
    pub nested_units: bool,
}

impl YoloScaleConfig {
    /// The channels of a layer of nominal width `nominal`.
    pub fn channels(
        &self,
        nominal: usize,
    ) -> usize {
        let scaled = nominal.min(self.max_channels) as f64 * self.width;
        (scaled / 8.0).ceil() as usize * 8
    }

    /// The units of a block of nominal repeat `nominal`.
    pub fn repeats(
        &self,
        nominal: usize,
    ) -> usize {
        if nominal > 1 {
            ((nominal as f64 * self.depth).round_ties_even() as usize).max(1)
        } else {
            nominal
        }
    }
}

/// A YOLO image classifier's policy: its generation's layer table at a
/// scale, with a classification head, lowering to the generic conv net's
/// structure ([`ConvNetStructureConfig`]).
///
/// The model is the conv net: a stem of one strided `3x3` conv block; four
/// stages, each a strided `3x3` conv block and then a cross-stage
/// aggregation (an entry `1x1` conv whose channel halves are the bypass and
/// the chain's input, a chain of units, the chain's input and every unit's
/// output kept, a `1x1` fuse); a `1x1` conv block to the head's width before
/// the global average pool; and a linear head. Every conv block is a
/// bias-free conv, a batch norm and a `SiLU`, padded to keep its size before
/// its stride; the attention's and the feed-forward's last blocks have no
/// activation.
///
/// The units, by generation ([`YoloGeneration`]):
/// - a wide residual pair (`YOLOv8`'s): two `3x3` conv blocks on the hidden
///   width, the input added after them;
/// - a narrow residual pair: the same through half the hidden width;
/// - a nested aggregation: two `1x1` projections of the input to half its width
///   (the chain's input and the bypass), a chain of two wide residual pairs,
///   its last output kept, the chain's output before the bypass, a `1x1` fuse.
///
/// `YOLO11`'s last stage ends in an attention aggregation: halves, a chain
/// of attention layers (each two residual steps: a spatial self-attention
/// with one head per 64 channels, then a feed-forward of a `1x1` conv block
/// to twice the width and one back), the last layer's output kept, the
/// bypass first, a `1x1` fuse.
#[derive(Config, Debug)]
pub struct YoloClassifierContractConfig {
    /// The generation: its layer table.
    pub generation: YoloGeneration,

    /// The size.
    pub scale: YoloScaleConfig,

    /// The classes.
    #[config(default = 1000)]
    pub num_classes: usize,

    /// The image channels.
    #[config(default = 3)]
    pub in_channels: usize,

    /// The channels of the conv block before the pool: the head's
    /// features. Not scaled.
    #[config(default = 1280)]
    pub head_width: usize,

    /// The batch norms' epsilon.
    #[config(default = 1e-5)]
    pub norm_eps: f64,

    /// The head's dropout before its linear layer (training only).
    #[config(default = 0.0)]
    pub drop_rate: f64,
}

/// A cross-stage block's units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum YoloUnit {
    /// Two `3x3` conv blocks on the hidden width, the input added.
    WidePair,

    /// Two `3x3` conv blocks through half the hidden width, the input added.
    NarrowPair,

    /// A nested aggregation of two wide pairs.
    Nested,
}

/// One stage of a generation's layer table, in nominal widths and repeats.
#[derive(Debug, Clone, Copy)]
struct YoloStageRow {
    /// The strided conv's width.
    conv: usize,

    /// The cross-stage block's output width.
    block: usize,

    /// The cross-stage block's units.
    repeat: usize,

    /// The hidden width's share of the block's width, as `1 / hidden_div`.
    hidden_div: usize,

    /// The units' kind, at a scale whose units are not all nested.
    unit: YoloUnit,
}

/// A generation's table: the stem's nominal width, the stages, and the
/// attention aggregation after the last stage's block (nominal width and
/// repeat), if any.
fn layer_table(generation: YoloGeneration) -> (usize, [YoloStageRow; 4], Option<(usize, usize)>) {
    let row = |conv, block, repeat, hidden_div, unit| YoloStageRow {
        conv,
        block,
        repeat,
        hidden_div,
        unit,
    };
    match generation {
        YoloGeneration::V8 => (
            64,
            [
                row(128, 128, 3, 2, YoloUnit::WidePair),
                row(256, 256, 6, 2, YoloUnit::WidePair),
                row(512, 512, 6, 2, YoloUnit::WidePair),
                row(1024, 1024, 3, 2, YoloUnit::WidePair),
            ],
            None,
        ),
        YoloGeneration::V11 | YoloGeneration::V26 => (
            64,
            [
                row(128, 256, 2, 4, YoloUnit::NarrowPair),
                row(256, 512, 2, 4, YoloUnit::NarrowPair),
                row(512, 512, 2, 2, YoloUnit::Nested),
                row(1024, 1024, 2, 2, YoloUnit::Nested),
            ],
            Some((1024, 2)),
        ),
    }
}

impl YoloClassifierContractConfig {
    /// A conv block: a bias-free `kernel x kernel` conv at `stride`, padded
    /// `kernel / 2`, a batch norm and a `SiLU`.
    fn conv(
        &self,
        channels: [usize; 2],
        kernel: usize,
        stride: usize,
    ) -> ConvBlock2dConfig {
        let pad = kernel / 2;
        ConvBlock2dConfig::new(
            Conv2dConfig::new(channels, [kernel, kernel])
                .with_stride([stride, stride])
                .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                .with_bias(false),
        )
        .with_norm(Some(
            BatchNormConfig::new(0).with_epsilon(self.norm_eps).into(),
        ))
        .with_act(Some(BunsenActivationConfig::Silu))
        .match_norm_features()
    }

    /// A conv block as [`conv`](Self::conv), without its activation.
    fn linear_conv(
        &self,
        channels: [usize; 2],
        kernel: usize,
    ) -> ConvBlock2dConfig {
        self.conv(channels, kernel, 1).with_act(None)
    }

    /// A residual pair on `channels` through `mid`: two `3x3` conv blocks,
    /// the input added after them, nothing after the add.
    fn residual_pair(
        &self,
        channels: usize,
        mid: usize,
    ) -> MapStep2dConfig {
        MapStep2dConfig::Residual(MapResidual2dConfig::new(MapSeq2dConfig::convs(vec![
            self.conv([channels, mid], 3, 1),
            self.conv([mid, channels], 3, 1),
        ])))
    }

    /// A nested aggregation on `channels`: two `1x1` projections to `g =
    /// channels / 2` (the chain's input and the bypass), a chain of two wide
    /// residual pairs on `g`, the last pair's output kept, the chain before
    /// the bypass, a `1x1` fuse from `2g`.
    fn nested(
        &self,
        channels: usize,
    ) -> MapStep2dConfig {
        let g = channels / 2;
        MapStep2dConfig::Aggregate(
            MapAggregate2dConfig::new(
                MapAggregateEntryConfig::Projections(MapAggregateProjectionsConfig::new(
                    self.conv([channels, g], 1, 1),
                    self.conv([channels, g], 1, 1),
                )),
                MapSeq2dConfig::new(vec![self.residual_pair(g, g), self.residual_pair(g, g)]),
                self.conv([2 * g, channels], 1, 1),
            )
            .with_keep(MapAggregateKeep::Last)
            .with_order(MapAggregateOrder::ChainFirst),
        )
    }

    /// One unit of `kind` on the hidden width `hidden`.
    fn unit(
        &self,
        kind: YoloUnit,
        hidden: usize,
    ) -> MapStep2dConfig {
        match kind {
            YoloUnit::WidePair => self.residual_pair(hidden, hidden),
            YoloUnit::NarrowPair => self.residual_pair(hidden, hidden / 2),
            YoloUnit::Nested => self.nested(hidden),
        }
    }

    /// The cross-stage aggregation from `in_channels` to `channels` through
    /// the hidden width `hidden`, of `units` units of `kind`: an entry `1x1`
    /// conv to `2 · hidden`, its halves the bypass and the chain's input; the
    /// chain's input and every unit's output kept, the bypass first; a `1x1`
    /// fuse from `(2 + units) · hidden` channels.
    fn aggregation(
        &self,
        [in_channels, channels]: [usize; 2],
        hidden: usize,
        units: usize,
        kind: YoloUnit,
    ) -> MapStep2dConfig {
        MapStep2dConfig::Aggregate(MapAggregate2dConfig::new(
            MapAggregateEntryConfig::Halves(self.conv([in_channels, 2 * hidden], 1, 1)),
            MapSeq2dConfig::new((0..units).map(|_| self.unit(kind, hidden)).collect()),
            self.conv([(2 + units) * hidden, channels], 1, 1),
        ))
    }

    /// An attention layer on `channels`: a residual of a spatial
    /// self-attention (one head per 64 channels, at least one), then a
    /// residual of a feed-forward (a `1x1` conv block to twice the width, one
    /// back without an activation).
    fn attention_layer(
        &self,
        channels: usize,
    ) -> [MapStep2dConfig; 2] {
        let residual =
            |steps| MapStep2dConfig::Residual(MapResidual2dConfig::new(MapSeq2dConfig::new(steps)));
        [
            residual(vec![MapStep2dConfig::SpatialAttention(
                SpatialSelfAttentionConfig::new(channels, (channels / 64).max(1))
                    .with_norm_eps(self.norm_eps),
            )]),
            residual(vec![
                MapStep2dConfig::Conv(self.conv([channels, 2 * channels], 1, 1)),
                MapStep2dConfig::Conv(self.linear_conv([2 * channels, channels], 1)),
            ]),
        ]
    }

    /// The attention aggregation on `channels`, of `layers` attention
    /// layers on the hidden width `h = channels / 2`: an entry `1x1` conv to
    /// `2h`, its halves the bypass and the chain's input; the last layer's
    /// output kept, the bypass first; a `1x1` fuse from `2h`.
    fn attention_aggregation(
        &self,
        channels: usize,
        layers: usize,
    ) -> MapStep2dConfig {
        let hidden = channels / 2;
        MapStep2dConfig::Aggregate(
            MapAggregate2dConfig::new(
                MapAggregateEntryConfig::Halves(self.conv([channels, 2 * hidden], 1, 1)),
                MapSeq2dConfig::new(
                    (0..layers)
                        .flat_map(|_| self.attention_layer(hidden))
                        .collect(),
                ),
                self.conv([2 * hidden, channels], 1, 1),
            )
            .with_keep(MapAggregateKeep::Last),
        )
    }

    /// The conv net's structure.
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal) for a scale of no
    /// width, no depth or no cap, nested units on a generation without them,
    /// or no classes; as the structure's validation.
    pub fn try_to_conv_net(&self) -> BunsenResult<ConvNetStructureConfig> {
        const OWNER: &str = "YoloClassifierContractConfig";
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
        let (stem, rows, attention) = layer_table(self.generation);
        let stem_width = self.scale.channels(stem);
        let mut width = stem_width;
        let last = rows.len() - 1;
        let stages: Vec<MapSeq2dConfig> = rows
            .iter()
            .enumerate()
            .map(|(idx, row)| {
                let conv = self.scale.channels(row.conv);
                let block = self.scale.channels(row.block);
                let kind = match row.unit {
                    YoloUnit::NarrowPair if self.scale.nested_units => YoloUnit::Nested,
                    kind => kind,
                };
                let mut steps = vec![
                    MapStep2dConfig::Conv(self.conv([width, conv], 3, 2)),
                    self.aggregation(
                        [conv, block],
                        block / row.hidden_div,
                        self.scale.repeats(row.repeat),
                        kind,
                    ),
                ];
                width = block;
                if let (true, Some((nominal, repeat))) = (idx == last, attention) {
                    let channels = self.scale.channels(nominal);
                    steps.push(self.attention_aggregation(channels, self.scale.repeats(repeat)));
                    width = channels;
                }
                MapSeq2dConfig::new(steps)
            })
            .collect();
        let structure = ConvNetStructureConfig::new(
            MapSeq2dConfig::convs(vec![self.conv([self.in_channels, stem_width], 3, 2)]),
            stages,
            ClassifierHeadConfig::new(self.head_width, self.num_classes)
                .with_drop_rate(self.drop_rate),
        )
        .with_pre_pool(Some(MapSeq2dConfig::convs(vec![self.conv(
            [width, self.head_width],
            1,
            1,
        )])));
        structure.try_validate()?;
        Ok(structure)
    }
}

impl ToStructureConfig for YoloClassifierContractConfig {
    type Structure = ConvNetStructureConfig;

    /// The conv net ([`try_to_conv_net`](Self::try_to_conv_net)).
    ///
    /// # Errors
    ///
    /// As [`try_to_conv_net`](Self::try_to_conv_net), under a frame naming
    /// the policy.
    fn try_to_structure(&self) -> BunsenResult<ConvNetStructureConfig> {
        self.try_to_conv_net()
            .context("YoloClassifierContractConfig")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        blocks::{
            images::models::conv_net::{
                ConvNetMeta,
                ConvNetModel,
            },
            maps::MapSeq2dMeta,
        },
        burner::module::ModuleInit,
        errors::testing::ErrorMatcher,
        support::testing::{
            cpu_device,
            expect_variant,
        },
    };

    /// The size rule: widths a multiple of 8 after the cap, repeats rounded
    /// ties-to-even with a floor of 1, a single block kept single.
    #[test]
    fn test_the_size_rule() {
        let n = YoloScaleConfig::new(0.33, 0.25, 1024);
        assert_eq!(
            [64, 128, 256, 512, 1024].map(|c| n.channels(c)),
            [16, 32, 64, 128, 256]
        );
        assert_eq!([1, 3, 6].map(|r| n.repeats(r)), [1, 1, 2]);
        let m = YoloScaleConfig::new(0.67, 0.75, 768);
        assert_eq!([64, 1024].map(|c| m.channels(c)), [48, 576]);
        assert_eq!([3, 6].map(|r| m.repeats(r)), [2, 4]);
        // 2.5 rounds to 2, as Python's `round` does.
        assert_eq!(YoloScaleConfig::new(0.5, 1.0, 1024).repeats(5), 2);
    }

    /// A `YOLOv8` n's tree: a 16-wide stem, stages 32 to 256 wide of 1, 2, 2,
    /// 1 pairs, a 1280-wide conv before the pool.
    #[test]
    fn test_v8n_lowering() {
        let structure = YoloClassifierContractConfig::new(
            YoloGeneration::V8,
            YoloScaleConfig::new(0.33, 0.25, 1024),
        )
        .to_structure();
        assert_eq!(structure.stem.out_channels(), Some(16));
        let units: Vec<usize> = structure
            .stages
            .iter()
            .map(|stage| {
                expect_variant!(let MapStep2dConfig::Aggregate(agg) = &stage.steps[1], "an aggregation");
                agg.chain.steps.len()
            })
            .collect();
        assert_eq!(units, [1, 2, 2, 1]);
        let widths: Vec<_> = structure.stages.iter().map(|s| s.out_channels()).collect();
        assert_eq!(widths, [Some(32), Some(64), Some(128), Some(256)]);
        expect_variant!(
            let MapStep2dConfig::Aggregate(agg) = &structure.stages[1].steps[1],
            "an aggregation",
        );
        assert_eq!(agg.concat_channels(), 4 * 32);
        assert_eq!(
            (structure.d_features(), structure.num_classes()),
            (1280, 1000)
        );
    }

    /// `YOLO26` lowers as `YOLO11` does, at every released size.
    #[test]
    fn test_v26_is_v11s_table() {
        for nested in [false, true] {
            let scale = YoloScaleConfig::new(1.0, 0.25, 512).with_nested_units(nested);
            let lower = |generation| {
                format!(
                    "{:?}",
                    YoloClassifierContractConfig::new(generation, scale)
                        .try_to_conv_net()
                        .unwrap()
                )
            };
            assert_eq!(lower(YoloGeneration::V26), lower(YoloGeneration::V11));
        }
    }

    /// A scale of no width, nested units on `YOLOv8`, or no classes, is
    /// `Illegal`.
    #[test]
    fn test_illegal_policies() {
        let config = |scale| YoloClassifierContractConfig::new(YoloGeneration::V8, scale);
        ErrorMatcher::illegal()
            .constraint("YoloClassifierContractConfig", "scale")
            .assert_err(&config(YoloScaleConfig::new(0.33, 0.0, 1024)).try_to_structure());
        ErrorMatcher::illegal()
            .constraint("YoloClassifierContractConfig", "scale")
            .assert_err(
                &config(YoloScaleConfig::new(0.33, 0.25, 1024).with_nested_units(true))
                    .try_to_structure(),
            );
        ErrorMatcher::illegal()
            .constraint("YoloClassifierContractConfig", "num_classes")
            .assert_err(
                &config(YoloScaleConfig::new(0.33, 0.25, 1024))
                    .with_num_classes(0)
                    .try_to_structure(),
            );
    }

    /// Stochastic depth reaches the residual pairs inside the aggregations'
    /// chains: a `YOLOv8` n's six, ramped from 0 to the rate in net order.
    /// `DropBlock` is refused: the classifier has no drop site.
    #[test]
    fn test_regularizers_reach_the_aggregations() {
        let model: ConvNetModel = YoloClassifierContractConfig::new(
            YoloGeneration::V8,
            YoloScaleConfig::new(0.33, 0.25, 1024),
        )
        .to_structure()
        .init(&cpu_device());
        assert_eq!(model.residuals().count(), 6);

        let rates: Vec<f64> = model
            .clone()
            .with_stochastic_path_depth(0.1)
            .residuals()
            .map(|r| r.drop_path.as_ref().map_or(0.0, |d| d.drop_prob))
            .collect();
        let expected = [0.0, 0.02, 0.04, 0.06, 0.08, 0.1];
        for (got, want) in rates.iter().zip(expected) {
            assert!((got - want).abs() < 1e-12, "{rates:?}");
        }
        assert_eq!(rates.len(), expected.len());

        ErrorMatcher::illegal()
            .constraint("ConvNetModel", "options")
            .assert_err(&model.try_with_stochastic_drop_block(0.1));
    }
}
