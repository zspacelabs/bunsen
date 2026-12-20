// The YOLO depth estimators' policy: a generation's depth table at a scale,
// lowered to the generic dense model.

use alloc::{
    format,
    string::ToString,
    vec,
};

use burn::{
    config::Config,
    nn::{
        conv::{
            Conv2dConfig,
            ConvTranspose2dConfig,
        },
        interpolate::{
            Interpolate2dConfig,
            InterpolateMode,
        },
    },
};

use crate::{
    blocks::{
        conv::ConvBlock2dConfig,
        images::{
            heads::{
                PyramidMapHeadConfig,
                PyramidMapStageConfig,
            },
            models::dense_prediction::{
                DenseBackboneConfig,
                DenseHeadConfig,
                DensePredictionStructureConfig,
                FusedDenseHeadConfig,
            },
            pyramid::{
                PyramidDirection,
                PyramidFusionConfig,
                PyramidMerge,
                PyramidPassConfig,
                PyramidResampleConfig,
                PyramidStepConfig,
            },
        },
        maps::{
            MapExpAffine2dConfig,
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
    kits::images::support::{
        card::{
            DepthKind,
            ImageDepthCard,
        },
        yolo::{
            YOLO_TAPS,
            YoloBody,
            YoloGeneration,
            YoloLayers,
            YoloScaleConfig,
        },
    },
};

/// The name of a YOLO depth estimator's depth map.
pub const YOLO_DEPTH_SET: &str = "depth";

/// A YOLO depth estimator's policy: its generation's depth table at a scale,
/// lowered to the generic dense model's structure
/// ([`DensePredictionStructureConfig`]).
///
/// The model, for `YOLO26` (the one generation released):
/// - **Backbone and fusion:** the `YOLO26` detector's
///   ([`YoloDetectorContractConfig`](crate::kits::images::detection::yolo::YoloDetectorContractConfig)),
///   both passes: three levels at strides 8, 16 and 32.
/// - **Head:** a map head, [`YOLO_DEPTH_SET`], at stride 4, of width `c`
///   ([`head_width`](Self::head_width)):
///   1. a feature pyramid network of its own: each level through a `1x1` conv
///      block to `c` (its lateral); from the coarsest, the running map
///      upsampled `x2` bilinearly with aligned corners, added to the next finer
///      lateral, and refined by two `3x3` conv blocks;
///   2. on the finest: a `3x3` conv block to `c / 2`; a transposed conv (kernel
///      2, stride 2, biased) to `c / 2`; a `3x3` conv block to `c / 4`; a plain
///      biased `1x1` conv to one channel;
///   3. the log-depth clamped to [`clamp`](Self::clamp), then `exp(a · x + b)`,
///      `a` and `b` the release file's calibration: metres.
///
/// Every conv block is a bias-free conv, a batch norm at `norm_eps` and a
/// `SiLU`.
#[derive(Config, Debug)]
pub struct YoloDepthEstimatorContractConfig {
    /// The generation: its depth table.
    pub generation: YoloGeneration,

    /// The size.
    pub scale: YoloScaleConfig,

    /// The head's width `c`, at every size: a multiple of 4.
    #[config(default = 256)]
    pub head_width: usize,

    /// The `[low, high]` the log-depth is clamped to.
    #[config(default = "[-4.0, 5.0]")]
    pub clamp: [f64; 2],

    /// The image channels.
    #[config(default = 3)]
    pub in_channels: usize,

    /// The batch norms' epsilon.
    #[config(default = 1e-3)]
    pub norm_eps: f64,
}

impl YoloDepthEstimatorContractConfig {
    /// The card's depth data: metric depth in [`YOLO_DEPTH_SET`], resized to
    /// the source bilinearly with aligned corners (the
    /// [`SourceMapResize`](crate::ops::images::source_maps::SourceMapResize)
    /// default), as Ultralytics' predictor resizes it.
    pub fn depth_card(&self) -> ImageDepthCard {
        ImageDepthCard::new(YOLO_DEPTH_SET, DepthKind::Metric)
    }
}

impl ToStructureConfig for YoloDepthEstimatorContractConfig {
    type Structure = DensePredictionStructureConfig;

    /// The dense model's structure.
    ///
    /// # Errors
    ///
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
    /// generation before `YOLO26` (none released a depth estimator);
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a scale of no
    /// width, no depth or no cap, or a head width that is not a positive
    /// multiple of 4; as the structure's validation.
    ///
    /// Each error but the policy's own constraints, which name it, comes under
    /// a frame naming the policy.
    fn try_to_structure(&self) -> BunsenResult<DensePredictionStructureConfig> {
        const OWNER: &str = "YoloDepthEstimatorContractConfig";
        if self.generation != YoloGeneration::V26 {
            return Err(BunsenError::unsupported(format!(
                "a depth estimator on {:?}: only YOLO26's table is lowered",
                self.generation
            ))
            .context(OWNER));
        }
        let c = self.head_width;
        if c == 0 || !c.is_multiple_of(4) {
            return Err(ConstraintError::custom(
                OWNER,
                "head_width",
                format!("{c}: a positive multiple of 4"),
            )
            .into());
        }
        let layers = YoloLayers {
            norm_eps: self.norm_eps,
        };
        let YoloBody {
            backbone,
            fusion,
            levels,
        } = layers
            .try_body(OWNER, self.generation, &self.scale, self.in_channels, true)
            .context(OWNER)?;

        let refine = || {
            PyramidStepConfig::new(
                PyramidResampleConfig::Interpolate(
                    Interpolate2dConfig::new()
                        .with_scale_factor(Some([2.0, 2.0]))
                        .with_mode(InterpolateMode::Linear {
                            coordinate_transform:
                                burn::tensor::ops::CoordinateTransformMode::AlignCorners,
                        }),
                ),
                MapSeq2dConfig::convs(vec![layers.conv([c, c], 3, 1), layers.conv([c, c], 3, 1)]),
            )
            .with_merge(PyramidMerge::Add)
        };
        let head_fusion = PyramidFusionConfig::new(
            levels.to_vec(),
            vec![PyramidPassConfig::new(
                PyramidDirection::TopDown,
                vec![refine(), refine()],
            )],
        )
        .with_laterals(
            levels
                .iter()
                .map(|&width| MapSeq2dConfig::convs(vec![layers.conv([width, c], 1, 1)]))
                .collect(),
        );
        let mut post = MapSeq2dConfig::convs(vec![
            layers.conv([c / 2, c / 4], 3, 1),
            ConvBlock2dConfig::new(Conv2dConfig::new([c / 4, 1], [1, 1])).with_act(None),
        ]);
        post.steps.push(MapStep2dConfig::ExpAffine(
            MapExpAffine2dConfig::new(1).with_clamp(Some(self.clamp)),
        ));
        let head =
            PyramidMapHeadConfig::new(YOLO_DEPTH_SET.to_string(), vec![c; levels.len()], vec![])
                .with_pre(Some(MapSeq2dConfig::convs(vec![layers.conv(
                    [c, c / 2],
                    3,
                    1,
                )])))
                .with_stages(vec![PyramidMapStageConfig::new(
                    PyramidResampleConfig::Transposed(
                        ConvTranspose2dConfig::new([c / 2, c / 2], [2, 2]).with_stride([2, 2]),
                    ),
                    post,
                )]);
        let structure = DensePredictionStructureConfig::new(
            DenseBackboneConfig::ConvNet(backbone),
            YOLO_TAPS.to_vec(),
            fusion,
            vec![DenseHeadConfig::Fused(FusedDenseHeadConfig::new(
                head_fusion,
                vec![DenseHeadConfig::Map(head)],
            ))],
        );
        structure.try_validate().context(OWNER)?;
        Ok(structure)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        blocks::{
            images::{
                heads::PyramidMapHeadMeta,
                models::dense_prediction::DenseHeadMeta,
                pyramid::{
                    PyramidFusionMeta,
                    PyramidResampleMeta,
                },
            },
            maps::MapSeq2dMeta,
        },
        errors::testing::ErrorMatcher,
        ops::images::source_maps::SourceMapResize,
        support::testing::expect_variant,
    };

    /// `YOLO26` at n's scale: both passes; a depth head of width 256 behind a
    /// fusion of its own over the levels' 64, 128 and 256 channels, one
    /// channel out at stride 4.
    #[test]
    fn test_26_depth_lowering() {
        let policy = YoloDepthEstimatorContractConfig::new(
            YoloGeneration::V26,
            YoloScaleConfig::new(0.5, 0.25, 1024),
        );
        let structure = policy.try_to_structure().unwrap();
        assert_eq!(structure.fusion.passes.len(), 2);
        assert_eq!(structure.fusion.try_out_channels().unwrap(), [64, 128, 256]);
        expect_variant!(
            let [DenseHeadConfig::Fused(fused)] = structure.heads.as_slice(),
            "one fused head",
        );
        assert_eq!(structure.heads[0].in_channels(), [64, 128, 256]);
        let fusion = &fused.fusion;
        assert_eq!(fusion.try_out_channels().unwrap(), [256, 256, 256]);
        assert_eq!(fusion.laterals.len(), 3);
        assert_eq!(fusion.passes[0].steps.len(), 2);
        expect_variant!(
            let [DenseHeadConfig::Map(head)] = fused.heads.as_slice(),
            "one map head",
        );
        assert_eq!(head.name(), YOLO_DEPTH_SET);
        assert_eq!(head.in_channels(), [256, 256, 256]);
        assert!(head.collapse.is_empty());
        assert_eq!(head.pre.as_ref().unwrap().out_channels_for(256), 128);
        assert_eq!(head.try_out_channels().unwrap(), 1);
        expect_variant!(let [stage] = head.stages.as_slice(), "one stage");
        assert_eq!(stage.resample.upsample_factor(), Some([2, 2]));
        assert!(matches!(
            stage.refine.steps.last(),
            Some(MapStep2dConfig::ExpAffine(e)) if e.clamp == Some([-4.0, 5.0])
        ));
        assert_eq!(
            policy.depth_card(),
            ImageDepthCard {
                depth_set: "depth".to_string(),
                kind: DepthKind::Metric,
                resize: SourceMapResize::bilinear(true),
            }
        );
    }

    /// Before `YOLO26`, no table; a head width not a multiple of 4, or no
    /// scale: refused.
    #[test]
    fn test_refusals() {
        let scale = YoloScaleConfig::new(0.5, 0.25, 1024);
        for generation in [YoloGeneration::V8, YoloGeneration::V11] {
            ErrorMatcher::unsupported()
                .message_contains("only YOLO26")
                .assert_err(
                    &YoloDepthEstimatorContractConfig::new(generation, scale.clone())
                        .try_to_structure(),
                );
        }
        let v26 = YoloDepthEstimatorContractConfig::new(YoloGeneration::V26, scale);
        for width in [0, 30] {
            ErrorMatcher::constraint()
                .constraint_on("YoloDepthEstimatorContractConfig", "head_width")
                .assert_err(&v26.clone().with_head_width(width).try_to_structure());
        }
        let mut no_width = v26;
        no_width.scale = YoloScaleConfig::new(0.0, 0.25, 1024);
        ErrorMatcher::constraint()
            .constraint_on("YoloDepthEstimatorContractConfig", "scale")
            .assert_err(&no_width.try_to_structure());
    }
}
