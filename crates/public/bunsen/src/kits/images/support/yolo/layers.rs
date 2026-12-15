//! The YOLO releases' size rule and layer-table blocks.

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
        pool::MaxPool2dConfig,
    },
};

use crate::{
    blocks::{
        activation::BunsenActivationConfig,
        conv::ConvBlock2dConfig,
        images::attention::SpatialSelfAttentionConfig,
        maps::{
            MapAggregate2dConfig,
            MapAggregateEntryConfig,
            MapAggregateKeep,
            MapAggregateOrder,
            MapAggregateProjectionsConfig,
            MapResidual2dConfig,
            MapSeq2dConfig,
            MapShortcut2dConfig,
            MapStep2dConfig,
        },
    },
    errors::{
        BunsenResult,
        ConstraintError,
    },
};

/// Which generation's layer tables a YOLO model is built from: its backbone,
/// and the detection, semantic segmentation and depth tables built on it.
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
    /// Checks the scale is one `generation` builds, naming `owner`'s `scale`
    /// field.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), naming `owner`'s
    /// `scale`, for a scale of no width, no depth or no cap, or nested units
    /// on `YOLOv8`, whose cross-stage blocks have none.
    pub fn try_validate_for(
        &self,
        owner: &'static str,
        generation: YoloGeneration,
    ) -> BunsenResult<()> {
        if !(self.width > 0.0 && self.depth > 0.0) || self.max_channels == 0 {
            return Err(ConstraintError::custom(
                owner,
                "scale",
                "a depth and width multiple above 0, and a cap",
            )
            .into());
        }
        if self.nested_units && generation == YoloGeneration::V8 {
            return Err(ConstraintError::custom(
                owner,
                "scale",
                "nested units on YOLOv8, whose cross-stage blocks have none",
            )
            .into());
        }
        Ok(())
    }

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

/// A cross-stage block's units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum YoloUnit {
    /// Two `3x3` conv blocks on the hidden width, the input added.
    WidePair,

    /// Two `3x3` conv blocks through half the hidden width, the input added.
    NarrowPair,

    /// A nested aggregation of two wide pairs.
    Nested,

    /// Two `3x3` conv blocks on the hidden width, the input not added (a
    /// detection neck's).
    PlainPair,

    /// A narrow residual pair, then an attention layer, on the hidden width,
    /// as one unit (`YOLO26`'s last fusion block).
    PairThenAttention,
}

impl YoloUnit {
    /// The kind at `scale`: a narrow pair is a nested aggregation where the
    /// scale nests every block's units; any other kind is itself.
    pub(crate) fn at(
        self,
        scale: &YoloScaleConfig,
    ) -> Self {
        match self {
            YoloUnit::NarrowPair if scale.nested_units => YoloUnit::Nested,
            kind => kind,
        }
    }
}

/// One stage of a generation's backbone table, in nominal widths and repeats.
#[derive(Debug, Clone, Copy)]
pub(crate) struct YoloStageRow {
    /// The strided conv's width.
    pub(crate) conv: usize,

    /// The cross-stage block's output width.
    pub(crate) block: usize,

    /// The cross-stage block's units.
    pub(crate) repeat: usize,

    /// The hidden width's share of the block's width, as `1 / hidden_div`.
    pub(crate) hidden_div: usize,

    /// The units' kind, at a scale whose units are not all nested.
    pub(crate) unit: YoloUnit,
}

/// A generation's backbone table: the stem's nominal width; the four stages;
/// and the attention aggregation after the last stage's block (its nominal
/// width and repeat), if any. The classifiers and the detectors share it.
pub(crate) fn yolo_backbone_table(
    generation: YoloGeneration
) -> (usize, [YoloStageRow; 4], Option<(usize, usize)>) {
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

/// The blocks of a YOLO layer table, as map steps: every conv block a
/// bias-free conv, a batch norm at `norm_eps` and a `SiLU`, padded to keep
/// its size before its stride.
#[derive(Debug, Clone, Copy)]
pub(crate) struct YoloLayers {
    /// The batch norms' epsilon.
    pub(crate) norm_eps: f64,
}

impl YoloLayers {
    /// A conv block: a bias-free `kernel x kernel` conv at `stride`, padded
    /// `kernel / 2`, a batch norm and a `SiLU`.
    pub(crate) fn conv(
        &self,
        channels: [usize; 2],
        kernel: usize,
        stride: usize,
    ) -> ConvBlock2dConfig {
        ConvBlock2dConfig::padded(channels, kernel, stride)
            .with_norm(Some(
                BatchNormConfig::new(0).with_epsilon(self.norm_eps).into(),
            ))
            .with_act(Some(BunsenActivationConfig::Silu))
            .match_norm_features()
    }

    /// A conv block as [`conv`](Self::conv), without its activation.
    pub(crate) fn linear_conv(
        &self,
        channels: [usize; 2],
        kernel: usize,
    ) -> ConvBlock2dConfig {
        self.conv(channels, kernel, 1).with_act(None)
    }

    /// A residual pair on `channels` through `mid`: two `3x3` conv blocks,
    /// the input added after them, nothing after the add.
    pub(crate) fn residual_pair(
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
    pub(crate) fn nested(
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
    pub(crate) fn unit(
        &self,
        kind: YoloUnit,
        hidden: usize,
    ) -> MapStep2dConfig {
        match kind {
            YoloUnit::WidePair => self.residual_pair(hidden, hidden),
            YoloUnit::NarrowPair => self.residual_pair(hidden, hidden / 2),
            YoloUnit::Nested => self.nested(hidden),
            YoloUnit::PlainPair => self.plain_pair(hidden),
            YoloUnit::PairThenAttention => self.pair_then_attention(hidden),
        }
    }

    /// A plain pair on `channels`: two `3x3` conv blocks, the input not
    /// added (a residual step without a shortcut).
    pub(crate) fn plain_pair(
        &self,
        channels: usize,
    ) -> MapStep2dConfig {
        MapStep2dConfig::Residual(
            MapResidual2dConfig::new(MapSeq2dConfig::convs(vec![
                self.conv([channels, channels], 3, 1),
                self.conv([channels, channels], 3, 1),
            ]))
            .with_shortcut(MapShortcut2dConfig::PathOnly),
        )
    }

    /// A narrow residual pair on `channels`, then an attention layer on
    /// `channels`, as one step: a sequence that adds nothing around itself
    /// (a residual step without a shortcut), so an aggregation that keeps
    /// every unit's output keeps only its end.
    pub(crate) fn pair_then_attention(
        &self,
        channels: usize,
    ) -> MapStep2dConfig {
        let [attention, feed_forward] = self.attention_layer(channels);
        MapStep2dConfig::Residual(
            MapResidual2dConfig::new(MapSeq2dConfig::new(vec![
                self.residual_pair(channels, channels / 2),
                attention,
                feed_forward,
            ]))
            .with_shortcut(MapShortcut2dConfig::PathOnly),
        )
    }

    /// The pooling aggregation on `channels`: a whole entry `1x1` conv block
    /// to `h = channels / 2`, activated when `activated` (`YOLOv8`'s and
    /// `YOLO11`'s; `YOLO26`'s is not), a chain of three `5x5` stride-1 max
    /// pools padded 2, the entry and every pool kept, a `1x1` fuse from `4h`;
    /// its input added to its output when `residual` (`YOLO26`'s).
    pub(crate) fn pooling_aggregation(
        &self,
        channels: usize,
        activated: bool,
        residual: bool,
    ) -> MapStep2dConfig {
        let hidden = channels / 2;
        let pool = || {
            MapStep2dConfig::MaxPool(
                MaxPool2dConfig::new([5, 5])
                    .with_strides([1, 1])
                    .with_padding(PaddingConfig2d::Explicit(2, 2, 2, 2)),
            )
        };
        let entry = match activated {
            true => self.conv([channels, hidden], 1, 1),
            false => self.linear_conv([channels, hidden], 1),
        };
        let aggregation = MapStep2dConfig::Aggregate(MapAggregate2dConfig::new(
            MapAggregateEntryConfig::Whole(entry),
            MapSeq2dConfig::new(vec![pool(), pool(), pool()]),
            self.conv([4 * hidden, channels], 1, 1),
        ));
        match residual {
            true => MapStep2dConfig::Residual(MapResidual2dConfig::new(MapSeq2dConfig::new(vec![
                aggregation,
            ]))),
            false => aggregation,
        }
    }

    /// A head tower from `in_channels` to `out`: two `3x3` conv blocks to
    /// `width`, then a plain biased `1x1` conv (no norm, no activation).
    pub(crate) fn tower(
        &self,
        in_channels: usize,
        width: usize,
        out: usize,
    ) -> MapSeq2dConfig {
        MapSeq2dConfig::convs(vec![
            self.conv([in_channels, width], 3, 1),
            self.conv([width, width], 3, 1),
            ConvBlock2dConfig::new(Conv2dConfig::new([width, out], [1, 1])).with_act(None),
        ])
    }

    /// A depthwise conv block on `channels`: a bias-free `3x3` conv with a
    /// group per channel, padded 1, a batch norm and a `SiLU`.
    pub(crate) fn depthwise(
        &self,
        channels: usize,
    ) -> ConvBlock2dConfig {
        let block = self.conv([channels, channels], 3, 1);
        ConvBlock2dConfig {
            conv: block.conv.with_groups(channels),
            ..block
        }
    }

    /// A depthwise head tower from `in_channels` to `out`: a depthwise conv
    /// block and a `1x1` conv block to `width`; a depthwise conv block and a
    /// `1x1` conv block on `width`; a plain biased `1x1` conv (no norm, no
    /// activation).
    pub(crate) fn depthwise_tower(
        &self,
        in_channels: usize,
        width: usize,
        out: usize,
    ) -> MapSeq2dConfig {
        MapSeq2dConfig::convs(vec![
            self.depthwise(in_channels),
            self.conv([in_channels, width], 1, 1),
            self.depthwise(width),
            self.conv([width, width], 1, 1),
            ConvBlock2dConfig::new(Conv2dConfig::new([width, out], [1, 1])).with_act(None),
        ])
    }

    /// The four stages of a backbone table at `scale`, from the stem's
    /// `width`: each a strided `3x3` conv block and its cross-stage block,
    /// the table's units taken at the scale ([`YoloUnit::at`]). Returns the
    /// stages and each one's output width.
    pub(crate) fn stages(
        &self,
        rows: &[YoloStageRow; 4],
        scale: &YoloScaleConfig,
        mut width: usize,
    ) -> (Vec<MapSeq2dConfig>, [usize; 4]) {
        let mut widths = [0; 4];
        let stages = rows
            .iter()
            .enumerate()
            .map(|(idx, row)| {
                let conv = scale.channels(row.conv);
                let block = scale.channels(row.block);
                let steps = vec![
                    MapStep2dConfig::Conv(self.conv([width, conv], 3, 2)),
                    self.aggregation(
                        [conv, block],
                        block / row.hidden_div,
                        scale.repeats(row.repeat),
                        row.unit.at(scale),
                    ),
                ];
                width = block;
                widths[idx] = block;
                MapSeq2dConfig::new(steps)
            })
            .collect();
        (stages, widths)
    }

    /// The cross-stage aggregation from `in_channels` to `channels` through
    /// the hidden width `hidden`, of `units` units of `kind`: an entry `1x1`
    /// conv to `2 · hidden`, its halves the bypass and the chain's input; the
    /// chain's input and every unit's output kept, the bypass first; a `1x1`
    /// fuse from `(2 + units) · hidden` channels.
    pub(crate) fn aggregation(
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
    pub(crate) fn attention_layer(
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
    pub(crate) fn attention_aggregation(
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::assert_config_eq,
    };

    /// A scale needs a width, a depth and a cap; nested units are refused
    /// on `YOLOv8` alone. Each refusal names the owner's `scale`.
    #[test]
    fn test_try_validate_for() {
        let n = YoloScaleConfig::new(0.33, 0.25, 1024);
        let nested = YoloScaleConfig::new(1.0, 0.25, 512).with_nested_units(true);
        for generation in [YoloGeneration::V8, YoloGeneration::V11, YoloGeneration::V26] {
            n.try_validate_for("Owner", generation).unwrap();
            for bad in [
                YoloScaleConfig::new(0.0, 0.25, 1024),
                YoloScaleConfig::new(0.33, 0.0, 1024),
                YoloScaleConfig::new(0.33, 0.25, 0),
            ] {
                ErrorMatcher::constraint()
                    .constraint_on("Owner", "scale")
                    .assert_err(&bad.try_validate_for("Owner", generation));
            }
        }
        nested
            .try_validate_for("Owner", YoloGeneration::V11)
            .unwrap();
        nested
            .try_validate_for("Owner", YoloGeneration::V26)
            .unwrap();
        ErrorMatcher::constraint()
            .constraint_on("Owner", "scale")
            .assert_err(&nested.try_validate_for("Owner", YoloGeneration::V8));
    }

    /// A conv block is a bias-free `kernel x kernel` conv at the stride,
    /// padded `kernel / 2` on every side, a batch norm at the layers'
    /// epsilon sized to the conv's output, and a `SiLU`.
    #[test]
    fn test_conv() {
        let layers = YoloLayers { norm_eps: 1e-3 };
        for (kernel, stride) in [(1, 1), (3, 1), (3, 2)] {
            let pad = kernel / 2;
            assert_config_eq(
                &format!("kernel {kernel}, stride {stride}"),
                &layers.conv([16, 32], kernel, stride),
                &ConvBlock2dConfig::new(
                    Conv2dConfig::new([16, 32], [kernel, kernel])
                        .with_stride([stride, stride])
                        .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                        .with_bias(false),
                )
                .with_norm(Some(BatchNormConfig::new(32).with_epsilon(1e-3).into()))
                .with_act(Some(BunsenActivationConfig::Silu)),
            );
        }
    }
}
