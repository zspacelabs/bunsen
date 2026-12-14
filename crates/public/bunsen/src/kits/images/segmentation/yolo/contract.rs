// The YOLO semantic segmenters' policy: a generation's semantic table at a
// scale, lowered to the generic dense model.

use alloc::{
    format,
    string::ToString,
    vec,
};

use burn::{
    config::Config,
    nn::conv::Conv2dConfig,
};

use crate::{
    blocks::{
        conv::ConvBlock2dConfig,
        images::{
            heads::PyramidMapHeadConfig,
            models::dense_prediction::{
                DenseBackboneConfig,
                DenseHeadConfig,
                DensePredictionConfig,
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
    kits::images::support::{
        card::ImageSegmentationCard,
        ultralytics::{
            YOLO_TAPS,
            YoloBody,
            YoloGeneration,
            YoloLayers,
            YoloScaleConfig,
        },
    },
};

/// The name of a YOLO semantic segmenter's class-logit map.
pub const YOLO_SEMANTIC_CLASS_SET: &str = "classes";

/// A YOLO semantic segmenter's policy: its generation's semantic table at a
/// scale, lowered to the generic dense model's structure
/// ([`DensePredictionConfig`]).
///
/// The model, for `YOLO26` (the one generation released):
/// - **Backbone:** the `YOLO26` detector's
///   ([`YoloDetectorContractConfig`](crate::kits::images::detection::yolo::YoloDetectorContractConfig)),
///   tapped at its last three stages (strides 8, 16, 32).
/// - **Fusion:** the detector's top-down pass alone (a nearest `x2` upsample, a
///   concat before the tap, a nested cross-stage aggregation; nominal widths
///   512 and 256). The coarsest level is the backbone's last tap, unread.
/// - **Head:** a map head on the finest level, [`YOLO_SEMANTIC_CLASS_SET`]: a
///   `3x3` conv block on its width `c₁`, then a plain biased `1x1` conv to a
///   logit per class, at stride 8.
///
/// Every conv block is a bias-free conv, a batch norm at `norm_eps` and a
/// `SiLU`.
#[derive(Config, Debug)]
pub struct YoloSemanticSegmenterContractConfig {
    /// The generation: its semantic table.
    pub generation: YoloGeneration,

    /// The size.
    pub scale: YoloScaleConfig,

    /// The classes.
    #[config(default = 19)]
    pub num_classes: usize,

    /// The image channels.
    #[config(default = 3)]
    pub in_channels: usize,

    /// The batch norms' epsilon.
    #[config(default = 1e-3)]
    pub norm_eps: f64,
}

impl YoloSemanticSegmenterContractConfig {
    /// The dense model's structure.
    ///
    /// # Errors
    ///
    /// [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported) for a
    /// generation before `YOLO26` (none released a semantic segmenter);
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal) for a scale of no
    /// width, no depth or no cap, or no classes; as the structure's
    /// validation.
    pub fn try_to_dense(&self) -> BunsenResult<DensePredictionConfig> {
        const OWNER: &str = "YoloSemanticSegmenterContractConfig";
        if self.generation != YoloGeneration::V26 {
            return Err(BunsenError::unsupported(format!(
                "a semantic segmenter on {:?}: only YOLO26's table is lowered",
                self.generation
            )));
        }
        if self.num_classes == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "num_classes").into());
        }
        let layers = YoloLayers {
            norm_eps: self.norm_eps,
        };
        let YoloBody {
            backbone,
            fusion,
            levels,
        } = layers.try_body(OWNER, self.generation, &self.scale, self.in_channels, false)?;
        let width = levels[0];
        let head = PyramidMapHeadConfig::new(
            YOLO_SEMANTIC_CLASS_SET.to_string(),
            levels.to_vec(),
            vec![],
            MapSeq2dConfig::convs(vec![
                layers.conv([width, width], 3, 1),
                ConvBlock2dConfig::new(Conv2dConfig::new([width, self.num_classes], [1, 1]))
                    .with_act(None),
            ]),
        );
        let structure = DensePredictionConfig::new(
            DenseBackboneConfig::ConvNet(backbone),
            YOLO_TAPS.to_vec(),
            fusion,
            vec![DenseHeadConfig::Map(head)],
        );
        structure.try_validate()?;
        Ok(structure)
    }

    /// The card's segmentation data: the class logits in
    /// [`YOLO_SEMANTIC_CLASS_SET`].
    pub fn segmentation_card(&self) -> ImageSegmentationCard {
        ImageSegmentationCard {
            class_set: YOLO_SEMANTIC_CLASS_SET.to_string(),
        }
    }
}

impl ToStructureConfig for YoloSemanticSegmenterContractConfig {
    type Structure = DensePredictionConfig;

    /// The dense model ([`try_to_dense`](Self::try_to_dense)).
    ///
    /// # Errors
    ///
    /// As [`try_to_dense`](Self::try_to_dense), under a frame naming the
    /// policy.
    fn try_to_structure(&self) -> BunsenResult<DensePredictionConfig> {
        self.try_to_dense()
            .context("YoloSemanticSegmenterContractConfig")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        blocks::images::{
            heads::PyramidMapHeadMeta,
            pyramid::{
                PyramidDirection,
                PyramidFusionMeta,
            },
        },
        errors::testing::ErrorMatcher,
        support::testing::expect_variant,
    };

    /// `YOLO26` at n's scale: one top-down pass of two steps, a class head
    /// of 19 logits on the finest level's 64 channels, at stride 8.
    #[test]
    fn test_26_semantic_lowering() {
        let policy = YoloSemanticSegmenterContractConfig::new(
            YoloGeneration::V26,
            YoloScaleConfig::new(0.5, 0.25, 1024),
        );
        let structure = policy.try_to_dense().unwrap();
        assert_eq!(structure.fusion.passes.len(), 1);
        assert_eq!(
            structure.fusion.passes[0].direction,
            PyramidDirection::TopDown
        );
        assert_eq!(structure.fusion.passes[0].steps.len(), 2);
        assert_eq!(structure.fusion.try_out_channels().unwrap(), [64, 128, 256]);
        expect_variant!(
            let [DenseHeadConfig::Map(head)] = structure.heads.as_slice(),
            "one map head",
        );
        assert_eq!(head.name(), YOLO_SEMANTIC_CLASS_SET);
        assert_eq!(head.in_channels(), [64, 128, 256]);
        assert!(head.merge.is_empty());
        assert_eq!(head.try_out_channels().unwrap(), 19);
        assert_eq!(head.upsample_factor(), [1, 1]);
    }

    /// Before `YOLO26`, no table; no classes, or no scale: refused.
    #[test]
    fn test_refusals() {
        let scale = YoloScaleConfig::new(0.5, 0.25, 1024);
        for generation in [YoloGeneration::V8, YoloGeneration::V11] {
            ErrorMatcher::unsupported()
                .message_contains("only YOLO26")
                .assert_err(
                    &YoloSemanticSegmenterContractConfig::new(generation, scale.clone())
                        .try_to_dense(),
                );
        }
        let v26 = YoloSemanticSegmenterContractConfig::new(YoloGeneration::V26, scale);
        ErrorMatcher::illegal()
            .constraint("YoloSemanticSegmenterContractConfig", "num_classes")
            .assert_err(&v26.clone().with_num_classes(0).try_to_dense());
        let mut no_width = v26;
        no_width.scale = YoloScaleConfig::new(0.0, 0.25, 1024);
        ErrorMatcher::illegal()
            .constraint("YoloSemanticSegmenterContractConfig", "scale")
            .assert_err(&no_width.try_to_dense());
    }
}
