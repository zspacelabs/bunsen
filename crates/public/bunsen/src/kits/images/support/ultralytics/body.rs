//! The YOLO dense models' shared body: the backbone and the fusion.

use alloc::{
    vec,
    vec::Vec,
};

use super::{
    YoloGeneration,
    YoloLayers,
    YoloScaleConfig,
    YoloUnit,
    yolo_backbone_table,
};
use crate::{
    blocks::{
        images::{
            models::{
                classifier_head::ClassifierHeadConfig,
                conv_net::ConvNetStructureConfig,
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
    errors::{
        BunsenResult,
        ConstraintError,
    },
};

/// A YOLO dense model's body, below its heads: the backbone, the fusion over
/// its taps, and the fused levels' widths.
#[derive(Debug, Clone)]
pub(crate) struct YoloBody {
    /// The headless backbone.
    pub(crate) backbone: ConvNetStructureConfig,

    /// The fusion over the backbone's last three stages.
    pub(crate) fusion: PyramidFusionConfig,

    /// The fused levels' widths, finest first (strides 8, 16, 32).
    pub(crate) levels: [usize; 3],
}

/// The backbone's feature maps a YOLO fusion reads: its last three stages'
/// outputs (the stem's is map 0).
pub(crate) const YOLO_TAPS: [usize; 3] = [2, 3, 4];

impl YoloLayers {
    /// The body of `generation`'s dense models at `scale`, on images of
    /// `in_channels`: the classifier's backbone, headless, its last stage
    /// ending in the pooling aggregation (and, after `YOLOv8`, the attention
    /// aggregation); then the fusion's top-down pass and, with `bottom_up`,
    /// its bottom-up pass (a detector's; a semantic segmenter has none).
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal), naming `owner`'s
    /// `scale`, for a scale of no width, no depth or no cap, or nested units
    /// on `YOLOv8`.
    pub(crate) fn try_body(
        &self,
        owner: &'static str,
        generation: YoloGeneration,
        scale: &YoloScaleConfig,
        in_channels: usize,
        bottom_up: bool,
    ) -> BunsenResult<YoloBody> {
        if !(scale.width > 0.0 && scale.depth > 0.0) || scale.max_channels == 0 {
            return Err(ConstraintError::custom(
                owner,
                "scale",
                "a depth and width multiple above 0, and a cap",
            )
            .into());
        }
        if scale.nested_units && generation == YoloGeneration::V8 {
            return Err(ConstraintError::custom(
                owner,
                "scale",
                "nested units on YOLOv8, whose cross-stage blocks have none",
            )
            .into());
        }
        let v26 = generation == YoloGeneration::V26;
        let c = |nominal: usize| scale.channels(nominal);

        // Backbone: the classifier's stages, the last ending in the pooling
        // aggregation, then any attention aggregation.
        let (stem, rows, attention) = yolo_backbone_table(generation);
        let stem = c(stem);
        let (mut stages, widths) = self.stages(&rows, scale, stem);
        let mut width = widths[3];
        stages[3]
            .steps
            .push(self.pooling_aggregation(width, !v26, v26));
        if let Some((nominal, repeat)) = attention {
            width = c(nominal);
            stages[3]
                .steps
                .push(self.attention_aggregation(width, scale.repeats(repeat)));
        }
        let backbone = ConvNetStructureConfig::new(
            MapSeq2dConfig::convs(vec![self.conv([in_channels, stem], 3, 2)]),
            stages,
            ClassifierHeadConfig::new(width, 0),
        );
        let taps = [widths[1], widths[2], width];

        // Fusion: top-down to M and the finest level, bottom-up to the rest.
        // `YOLOv8`'s blocks are plain pairs, three at depth 1; `YOLO11`'s
        // residual, two, the last nested; `YOLO26`'s nested, two, the last
        // one pair-then-attention unit.
        let n = |repeat: usize| scale.repeats(repeat);
        let (unit, last) = match generation {
            YoloGeneration::V8 => ((YoloUnit::PlainPair, n(3)), (YoloUnit::PlainPair, n(3))),
            YoloGeneration::V11 => (
                (YoloUnit::NarrowPair.at(scale), n(2)),
                (YoloUnit::Nested, n(2)),
            ),
            YoloGeneration::V26 => ((YoloUnit::Nested, n(2)), (YoloUnit::PairThenAttention, 1)),
        };
        let fuse = |[r#in, out]: [usize; 2], (kind, units): (YoloUnit, usize)| {
            MapSeq2dConfig::new(vec![self.aggregation([r#in, out], out / 2, units, kind)])
        };
        let up = |channels: [usize; 2]| {
            PyramidStepConfig::new(PyramidResampleConfig::Nearest(2), fuse(channels, unit))
        };
        let down = |[r#in, out]: [usize; 2], channels: [usize; 2], kind: (YoloUnit, usize)| {
            PyramidStepConfig::new(
                PyramidResampleConfig::Steps(MapSeq2dConfig::convs(vec![self.conv(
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
        let mut passes: Vec<PyramidPassConfig> = vec![PyramidPassConfig::new(
            PyramidDirection::TopDown,
            vec![up([cc + b, m]), up([m + a, l1])],
        )];
        let levels = if bottom_up {
            passes.push(PyramidPassConfig::new(
                PyramidDirection::BottomUp,
                vec![
                    down([l1, d0], [d0 + m, l2], unit),
                    down([l2, d1], [d1 + cc, l3], last),
                ],
            ));
            [l1, l2, l3]
        } else {
            [l1, m, cc]
        };
        Ok(YoloBody {
            backbone,
            fusion: PyramidFusionConfig::new(taps.to_vec(), passes),
            levels,
        })
    }
}
