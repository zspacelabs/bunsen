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
        images::models::{
            classifier_head::ClassifierHeadConfig,
            conv_net::ConvNetStructureConfig,
        },
        maps::{
            MapAggregate2dConfig,
            MapAggregateEntryConfig,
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
    /// cross-stage block of residual pairs (repeats `3, 6, 6, 3`, nominal
    /// widths `128, 256, 512, 1024` on a 64-wide stem).
    V8,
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
/// a chain of residual pairs of `3x3` conv blocks, every chain map kept, a
/// `1x1` fuse); a `1x1` conv block to the head's width before the global
/// average pool; and a linear head. Every conv block is a bias-free conv, a
/// batch norm and a `SiLU`, padded to keep its size before its stride.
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

/// A generation's stages: each one's nominal width and nominal repeat.
fn stage_table(generation: YoloGeneration) -> ([usize; 1], [(usize, usize); 4]) {
    match generation {
        YoloGeneration::V8 => ([64], [(128, 3), (256, 6), (512, 6), (1024, 3)]),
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

    /// A residual pair on `channels`: two `3x3` conv blocks, the input added
    /// after them, nothing after the add.
    fn residual_pair(
        &self,
        channels: usize,
    ) -> MapStep2dConfig {
        MapStep2dConfig::Residual(MapResidual2dConfig::new(MapSeq2dConfig::convs(vec![
            self.conv([channels, channels], 3, 1),
            self.conv([channels, channels], 3, 1),
        ])))
    }

    /// The cross-stage aggregation on `channels`, of `units` residual
    /// pairs: an entry `1x1` conv to twice the hidden width `h = channels /
    /// 2`, its halves the bypass and the chain's input; the chain's input
    /// and every pair's output kept, the bypass first; a `1x1` fuse from
    /// `(2 + units) · h` channels.
    fn aggregation(
        &self,
        channels: usize,
        units: usize,
    ) -> MapStep2dConfig {
        let hidden = channels / 2;
        MapStep2dConfig::Aggregate(MapAggregate2dConfig::new(
            MapAggregateEntryConfig::Halves(self.conv([channels, 2 * hidden], 1, 1)),
            MapSeq2dConfig::new((0..units).map(|_| self.residual_pair(hidden)).collect()),
            self.conv([(2 + units) * hidden, channels], 1, 1),
        ))
    }

    /// The conv net's structure.
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal) for a scale of no
    /// width, no depth or no cap, or no classes; as the structure's
    /// validation.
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
        if self.num_classes == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "num_classes").into());
        }
        let ([stem], stages) = stage_table(self.generation);
        let stem_width = self.scale.channels(stem);
        let mut width = stem_width;
        let stages: Vec<MapSeq2dConfig> = stages
            .iter()
            .map(|&(nominal, repeat)| {
                let channels = self.scale.channels(nominal);
                let stage = MapSeq2dConfig::new(vec![
                    MapStep2dConfig::Conv(self.conv([width, channels], 3, 2)),
                    self.aggregation(channels, self.scale.repeats(repeat)),
                ]);
                width = channels;
                stage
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

    /// A scale of no width, or no classes, is `Illegal`.
    #[test]
    fn test_illegal_policies() {
        let config = |scale| YoloClassifierContractConfig::new(YoloGeneration::V8, scale);
        ErrorMatcher::illegal()
            .constraint("YoloClassifierContractConfig", "scale")
            .assert_err(&config(YoloScaleConfig::new(0.33, 0.0, 1024)).try_to_structure());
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
