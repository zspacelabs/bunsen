// Depth Anything's policy: a DINOv2 encoder under DPT's neck and depth head,
// lowered to the generic dense model.

use alloc::{
    format,
    string::ToString,
    vec,
    vec::Vec,
};

use burn::{
    config::Config,
    nn::{
        PaddingConfig2d,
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
        activation::BunsenActivationConfig,
        conv::{
            ConvBlock2dConfig,
            PreActConvConfig,
        },
        images::{
            heads::{
                PyramidMapHeadConfig,
                PyramidMapStageConfig,
            },
            models::dense_prediction::{
                DenseBackboneConfig,
                DenseHeadConfig,
                DensePredictionStructureConfig,
                VisionEncoderDenseBackboneConfig,
            },
            patching::pos_embed_resample::PosEmbedResample,
            pyramid::{
                PyramidDirection,
                PyramidFusionConfig,
                PyramidMerge,
                PyramidPassConfig,
                PyramidReassembleConfig,
                PyramidReassembleLevelConfig,
                PyramidResampleConfig,
                PyramidResizeConfig,
                PyramidResizeTarget,
                PyramidStepConfig,
            },
        },
        maps::{
            MapResidual2dConfig,
            MapScale2dConfig,
            MapSeq2dConfig,
            MapStep2dConfig,
        },
    },
    burner::module::ToStructureConfig,
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
    kits::images::support::{
        card::{
            DepthKind,
            ImageDepthCard,
        },
        vit::ViTContractConfig,
    },
    ops::images::source_maps::SourceMapResize,
};

/// The name of a Depth Anything model's depth map.
pub const DEPTH_ANYTHING_SET: &str = "depth";

/// What a Depth Anything model's head computes, and so what its map holds.
#[derive(Config, Debug, Copy, PartialEq)]
pub enum DepthAnythingOutput {
    /// Relative inverse depth: the last conv through a `ReLU`
    /// ([`DepthKind::RelativeInverse`]: unitless, near large).
    Relative,

    /// Metric depth: the last conv through a sigmoid, times `max_depth`
    /// ([`DepthKind::Metric`], metres).
    Metric {
        /// The largest depth the head gives, in metres (20 for the indoor
        /// models, 80 for the outdoor ones): positive and finite.
        max_depth: f64,
    },
}

impl DepthAnythingOutput {
    /// What the depth map holds.
    pub fn depth_kind(&self) -> DepthKind {
        match self {
            Self::Relative => DepthKind::RelativeInverse,
            Self::Metric { .. } => DepthKind::Metric,
        }
    }
}

/// A Depth Anything model's policy (`Depth-Anything-V2-*`): a `DINOv2` vision
/// encoder under DPT's neck and depth head, by `transformers`'
/// `DepthAnythingConfig`'s knobs where bunsen keeps them, lowered to the
/// generic dense model's structure ([`DensePredictionStructureConfig`]).
///
/// The model:
/// - **Backbone:** the [`encoder`](Self::encoder), headless, at any multiple of
///   its patch (its position table resampled by
///   [`pos_resample`](Self::pos_resample)); the [`taps`](Self::taps)' patch
///   tokens as maps, through the final norm under
///   [`norm_taps`](Self::norm_taps), the class token dropped.
/// - **Reassemble:** each tapped map through a biased `1x1` conv to its
///   [`neck_hidden_sizes`](Self::neck_hidden_sizes) width, then resampled by
///   its [`reassemble_factors`](Self::reassemble_factors) factor: a factor `k`
///   above 1 a transposed conv of kernel and stride `k`, 1 none, `1 / k` a
///   biased `3x3` conv of stride `k`, padded 1. At `DAv2`'s `[4, 2, 1, 0.5]`,
///   the levels sit at strides `p / 4`, `p / 2`, `p` and `2 p` of the patch
///   `p`.
/// - **Fusion** (DPT's refine, to
///   [`fusion_hidden_size`](Self::fusion_hidden_size) `f`): each level's
///   lateral a bias-free `3x3` conv to `f` and its fusion block's first
///   residual conv unit (`ReLU`, a biased `3x3` conv, `ReLU`, a biased `3x3`
///   conv, plus the input); the coarsest's instead its block's second unit and
///   biased `1x1` out-conv. One top-down pass: the carried level resized to its
///   neighbour's size (bilinear, corner-aligned), added to the lateral, then
///   the block's second unit and out-conv. The out-conv runs before the resize,
///   where DPT runs it after: equal but for rounding.
/// - **Head**, [`DEPTH_ANYTHING_SET`]: the finest level `x2` (bilinear,
///   corner-aligned: the finest fusion block's upsample), a biased `3x3` conv
///   to `f / 2`; resized to the input's size (bilinear, corner-aligned), a
///   biased `3x3` conv to [`head_hidden_size`](Self::head_hidden_size) and a
///   `ReLU`, a biased `1x1` conv to one channel and the
///   [`output`](Self::output)'s activation: a `ReLU` for
///   [`Relative`](DepthAnythingOutput::Relative); for
///   [`Metric`](DepthAnythingOutput::Metric), a `Sigmoid`, then a fixed scale
///   by its `max_depth` ([`MapScale2d`](crate::blocks::maps::MapScale2d)), the
///   map in metres.
#[derive(Config, Debug)]
pub struct DepthAnythingContractConfig {
    /// The vision encoder (`transformers`' `backbone_config`): headless, a
    /// class token, layer scale.
    pub encoder: ViTContractConfig,

    /// The encoder layers the neck reads, finest level first: 0-based layer
    /// indices (`transformers`' `out_indices` less one).
    pub taps: Vec<usize>,

    /// Each tap's width after its projection (`neck_hidden_sizes`), finest
    /// first.
    pub neck_hidden_sizes: Vec<usize>,

    /// The fusion's width (`fusion_hidden_size`): even.
    pub fusion_hidden_size: usize,

    /// Each tap's resample factor (`reassemble_factors`), finest first: a
    /// whole number, or one over one.
    #[config(default = "vec![4.0, 2.0, 1.0, 0.5]")]
    pub reassemble_factors: Vec<f64>,

    /// The head's hidden width (`head_hidden_size`).
    #[config(default = 32)]
    pub head_hidden_size: usize,

    /// Whether each tap goes through the encoder's final norm
    /// (`apply_layernorm`).
    #[config(default = true)]
    pub norm_taps: bool,

    /// How the encoder's position table meets an input of another grid:
    /// `transformers`' [`ToSize`](PosEmbedResample::ToSize) by default.
    #[config(default = "PosEmbedResample::ToSize")]
    pub pos_resample: PosEmbedResample,

    /// What the head computes (`depth_estimation_type`, `max_depth`).
    #[config(default = "DepthAnythingOutput::Relative")]
    pub output: DepthAnythingOutput,
}

/// The policy's name, in its errors.
const OWNER: &str = "DepthAnythingContractConfig";

impl DepthAnythingContractConfig {
    /// The card's depth data: the [`output`](Self::output)'s kind in
    /// [`DEPTH_ANYTHING_SET`], resized to the source bicubically, half-pixel
    /// (`SourceMapResize::bicubic(false)`), as `transformers`'
    /// `post_process_depth_estimation` resizes it.
    pub fn depth_card(&self) -> ImageDepthCard {
        ImageDepthCard::new(DEPTH_ANYTHING_SET, self.output.depth_kind())
            .with_resize(SourceMapResize::bicubic(false))
    }

    /// Tap `i`'s resample after its projection, by its factor: a transposed
    /// conv, none, or a strided conv.
    fn reassemble_resample(
        &self,
        i: usize,
        channels: usize,
    ) -> BunsenResult<Option<PyramidResampleConfig>> {
        let factor = self.reassemble_factors[i];
        let whole = |x: f64| (x >= 1.0 && x.fract() == 0.0 && x.is_finite()).then_some(x as usize);
        if factor == 1.0 {
            return Ok(None);
        }
        if let Some(k) = whole(factor) {
            return Ok(Some(PyramidResampleConfig::Transposed(
                ConvTranspose2dConfig::new([channels, channels], [k, k]).with_stride([k, k]),
            )));
        }
        if factor > 0.0
            && let Some(k) = whole(1.0 / factor)
        {
            return Ok(Some(PyramidResampleConfig::Steps(plain_convs(vec![
                biased_conv([channels, channels], 3, k, None),
            ]))));
        }
        Err(ConstraintError::custom(
            OWNER,
            format!("reassemble_factors[{i}]"),
            format!("{factor}: a whole number, or one over one"),
        )
        .into())
    }

    /// The reassemble of the tapped maps, `d` channels each.
    fn reassemble(
        &self,
        d: usize,
    ) -> BunsenResult<PyramidReassembleConfig> {
        let levels = self
            .neck_hidden_sizes
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                Ok(
                    PyramidReassembleLevelConfig::new(plain_convs(vec![biased_conv(
                        [d, c],
                        1,
                        1,
                        None,
                    )]))
                    .with_resample(self.reassemble_resample(i, c)?),
                )
            })
            .collect::<BunsenResult<Vec<_>>>()?;
        Ok(PyramidReassembleConfig::new(vec![d; levels.len()], levels))
    }

    /// DPT's fusion of the reassembled levels to `f` channels each.
    fn fusion(&self) -> PyramidFusionConfig {
        let f = self.fusion_hidden_size;
        let out_conv = || MapStep2dConfig::Conv(biased_conv([f, f], 1, 1, None));
        let coarsest = self.neck_hidden_sizes.len() - 1;
        let laterals = self
            .neck_hidden_sizes
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let mut steps = vec![
                    MapStep2dConfig::Conv(ConvBlock2dConfig::padded([c, f], 3, 1)),
                    residual_conv_unit(f),
                ];
                if i == coarsest {
                    steps.push(out_conv());
                }
                MapSeq2dConfig::new(steps)
            })
            .collect();
        let step = || {
            PyramidStepConfig::new(
                PyramidResampleConfig::Resize(PyramidResizeConfig::new(
                    PyramidResizeTarget::Neighbour,
                    InterpolateMode::Linear,
                    true,
                )),
                MapSeq2dConfig::new(vec![residual_conv_unit(f), out_conv()]),
            )
            .with_merge(PyramidMerge::Add)
        };
        PyramidFusionConfig::new(
            self.neck_hidden_sizes.clone(),
            vec![PyramidPassConfig::new(
                PyramidDirection::TopDown,
                (0..coarsest).map(|_| step()).collect(),
            )],
        )
        .with_laterals(laterals)
    }

    /// DPT's depth head over the fused levels, `f` channels each.
    fn head(&self) -> PyramidMapHeadConfig {
        let (f, hidden) = (self.fusion_hidden_size, self.head_hidden_size);
        let half = f / 2;
        let (out_act, scale) = match self.output {
            DepthAnythingOutput::Relative => (BunsenActivationConfig::Relu, None),
            DepthAnythingOutput::Metric { max_depth } => {
                (BunsenActivationConfig::Sigmoid, Some(max_depth))
            }
        };
        let mut last = plain_convs(vec![
            biased_conv([half, hidden], 3, 1, Some(BunsenActivationConfig::Relu)),
            biased_conv([hidden, 1], 1, 1, Some(out_act)),
        ]);
        if let Some(scale) = scale {
            last.steps
                .push(MapStep2dConfig::Scale(MapScale2dConfig::new(scale)));
        }
        PyramidMapHeadConfig::new(
            DEPTH_ANYTHING_SET.to_string(),
            vec![f; self.neck_hidden_sizes.len()],
            vec![],
        )
        .with_stages(vec![
            PyramidMapStageConfig::new(
                PyramidResampleConfig::Interpolate(
                    Interpolate2dConfig::new()
                        .with_scale_factor(Some([2.0, 2.0]))
                        .with_mode(InterpolateMode::Linear)
                        .with_align_corners(true),
                ),
                plain_convs(vec![biased_conv([f, half], 3, 1, None)]),
            ),
            PyramidMapStageConfig::new(
                PyramidResampleConfig::Resize(PyramidResizeConfig::new(
                    PyramidResizeTarget::Input,
                    InterpolateMode::Linear,
                    true,
                )),
                last,
            ),
        ])
    }
}

/// A biased `kernel x kernel` conv from `channels[0]` to `channels[1]` at
/// `stride`, padded `kernel / 2`, no norm, then `act`.
fn biased_conv(
    channels: [usize; 2],
    kernel: usize,
    stride: usize,
    act: Option<BunsenActivationConfig>,
) -> ConvBlock2dConfig {
    let block = ConvBlock2dConfig::padded(channels, kernel, stride).with_act(act);
    let conv = block.conv.clone().with_bias(true);
    ConvBlock2dConfig { conv, ..block }
}

/// The steps of `convs`, in order.
fn plain_convs(convs: Vec<ConvBlock2dConfig>) -> MapSeq2dConfig {
    MapSeq2dConfig::convs(convs)
}

/// DPT's residual conv unit over `width` channels: `ReLU`, a biased `3x3`
/// conv, `ReLU`, a biased `3x3` conv, plus the unit's input.
fn residual_conv_unit(width: usize) -> MapStep2dConfig {
    let conv = || {
        MapStep2dConfig::PreActConv(
            PreActConvConfig::new(
                Conv2dConfig::new([width, width], [3, 3])
                    .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                    .with_bias(true),
            )
            .with_act(Some(BunsenActivationConfig::Relu)),
        )
    };
    MapStep2dConfig::Residual(MapResidual2dConfig::new(MapSeq2dConfig::new(vec![
        conv(),
        conv(),
    ])))
}

impl ToStructureConfig for DepthAnythingContractConfig {
    type Structure = DensePredictionStructureConfig;

    /// The dense model's structure.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for no
    /// taps, taps, widths and factors of different counts, a factor that is
    /// neither a whole number nor one over one, an odd or zero fusion width,
    /// a zero head width, or a metric output's `max_depth` that is not
    /// positive and finite; as the encoder's lowering and the structure's
    /// validation.
    ///
    /// Each error but the policy's own, which name it, comes under a frame
    /// naming the policy.
    fn try_to_structure(&self) -> BunsenResult<DensePredictionStructureConfig> {
        if self.taps.is_empty() {
            return Err(ConstraintError::zero_or_empty(OWNER, "taps").into());
        }
        for (field, n) in [
            ("neck_hidden_sizes", self.neck_hidden_sizes.len()),
            ("reassemble_factors", self.reassemble_factors.len()),
        ] {
            if n != self.taps.len() {
                return Err(ConstraintError::new(
                    OWNER,
                    field,
                    Rule::Relation {
                        lhs: (format!("{field}.len()"), n.to_string()),
                        op: "==",
                        rhs: ("taps.len()".into(), self.taps.len().to_string()),
                    },
                )
                .into());
            }
        }
        let f = self.fusion_hidden_size;
        if f == 0 || !f.is_multiple_of(2) {
            return Err(ConstraintError::custom(
                OWNER,
                "fusion_hidden_size",
                format!("{f}: a positive even width"),
            )
            .into());
        }
        if self.head_hidden_size == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "head_hidden_size").into());
        }
        if let DepthAnythingOutput::Metric { max_depth } = self.output
            && !(max_depth.is_finite() && max_depth > 0.0)
        {
            return Err(ConstraintError::custom(
                OWNER,
                "output.max_depth",
                format!("{max_depth}: a positive, finite depth"),
            )
            .into());
        }
        let mut encoder = self
            .encoder
            .try_to_structure()
            .context("DepthAnythingContractConfig's encoder")?;
        encoder.tokens.pos_resample = self.pos_resample;
        let structure = DensePredictionStructureConfig::new(
            DenseBackboneConfig::VisionEncoder(VisionEncoderDenseBackboneConfig::new(
                encoder,
                self.norm_taps,
            )),
            self.taps.clone(),
            self.fusion(),
            vec![DenseHeadConfig::Map(self.head())],
        )
        .with_reassemble(Some(self.reassemble(self.encoder.embed_dim)?));
        structure.try_validate().context(OWNER)?;
        Ok(structure)
    }
}

#[cfg(test)]
mod tests {
    use num_rational::Ratio;

    use super::*;
    use crate::{
        blocks::images::{
            heads::PyramidMapHeadMeta,
            models::dense_prediction::{
                DenseHeadMeta,
                DensePredictionMeta,
            },
            pyramid::{
                PyramidFusionMeta,
                PyramidReassembleMeta,
            },
        },
        errors::testing::ErrorMatcher,
        support::testing::expect_variant,
    };

    /// `Depth-Anything-V2-Small`'s shape: `DINOv2-S` (384 wide, 12 layers of
    /// 6 heads, 518x518 in 14x14 patches, layer scale), tapped at layers 2,
    /// 5, 8 and 11, reassembled to 48, 96, 192 and 384, fused at 64.
    fn small() -> DepthAnythingContractConfig {
        DepthAnythingContractConfig::new(
            ViTContractConfig::new(518, 14, 384, 12, 6, 0).with_layer_scale(true),
            vec![2, 5, 8, 11],
            vec![48, 96, 192, 384],
            64,
        )
    }

    /// The small model's levels sit at strides `7/2`, 7, 14 and 28, fused at
    /// 64; its depth map is one channel at the input's size, the encoder's
    /// table resampled to the size.
    #[test]
    fn test_small_lowering() {
        let structure = small().try_to_structure().unwrap();
        expect_variant!(
            let DenseBackboneConfig::VisionEncoder(backbone) = &structure.backbone,
            "a vision encoder backbone",
        );
        assert!(backbone.norm_taps);
        assert_eq!(
            backbone.encoder.tokens.pos_resample,
            PosEmbedResample::ToSize
        );
        let reassemble = structure.reassemble.as_ref().unwrap();
        assert_eq!(reassemble.in_channels(), vec![384; 4]);
        assert_eq!(
            reassemble.try_out_channels().unwrap(),
            vec![48, 96, 192, 384]
        );
        assert_eq!(
            structure.try_level_strides().unwrap(),
            [
                Ratio::new(7, 2),
                Ratio::from(7),
                Ratio::from(14),
                Ratio::from(28)
            ]
            .map(|s| [s; 2])
            .to_vec()
        );
        assert_eq!(structure.input_multiple(), [14, 14]);
        assert_eq!(structure.fusion.try_out_channels().unwrap(), vec![64; 4]);
        expect_variant!(
            let [DenseHeadConfig::Map(head)] = structure.heads.as_slice(),
            "one map head",
        );
        assert_eq!(head.name(), DEPTH_ANYTHING_SET);
        assert_eq!(head.try_out_channels().unwrap(), 1);
        assert_eq!(
            structure.heads[0]
                .try_set_strides(&structure.try_level_strides().unwrap())
                .unwrap(),
            vec![vec![[Ratio::from(1); 2]]]
        );
        assert_eq!(small().depth_card().kind, DepthKind::RelativeInverse);
        assert_eq!(small().depth_card().resize, SourceMapResize::bicubic(false));
    }

    /// A metric head's last conv goes through a sigmoid, then its map is
    /// scaled by `max_depth`: one channel at the input's size, in metres.
    #[test]
    fn test_metric_lowering() {
        let metric = small().with_output(DepthAnythingOutput::Metric { max_depth: 20.0 });
        let structure = metric.try_to_structure().unwrap();
        expect_variant!(
            let [DenseHeadConfig::Map(head)] = structure.heads.as_slice(),
            "one map head",
        );
        assert_eq!(head.try_out_channels().unwrap(), 1);
        let steps = &head.stages.last().unwrap().refine.steps;
        expect_variant!(
            let [
                MapStep2dConfig::Conv(_),
                MapStep2dConfig::Conv(conv),
                MapStep2dConfig::Scale(scale),
            ] = steps.as_slice(),
            "a conv, a sigmoid conv and a scale",
        );
        assert!(matches!(conv.act, Some(BunsenActivationConfig::Sigmoid)));
        assert_eq!(scale.scale, 20.0);
        let relative = small().try_to_structure().unwrap();
        expect_variant!(
            let [DenseHeadConfig::Map(head)] = relative.heads.as_slice(),
            "one map head",
        );
        expect_variant!(
            let [MapStep2dConfig::Conv(_), MapStep2dConfig::Conv(conv)] =
                head.stages.last().unwrap().refine.steps.as_slice(),
            "a conv and a ReLU conv",
        );
        assert!(matches!(conv.act, Some(BunsenActivationConfig::Relu)));
        assert_eq!(metric.depth_card().kind, DepthKind::Metric);
    }

    /// Counts that disagree are refused, as are a factor that is not whole
    /// or one over one, an odd fusion width, no taps, and a metric
    /// `max_depth` that is not positive and finite.
    #[test]
    fn test_refusals() {
        for max_depth in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            ErrorMatcher::constraint()
                .constraint_on(OWNER, "output.max_depth")
                .assert_err(
                    &small()
                        .with_output(DepthAnythingOutput::Metric { max_depth })
                        .try_to_structure(),
                );
        }
        let mut short = small();
        short.neck_hidden_sizes.pop();
        ErrorMatcher::constraint()
            .constraint_on(OWNER, "neck_hidden_sizes")
            .assert_err(&short.try_to_structure());
        ErrorMatcher::constraint()
            .constraint_on(OWNER, "reassemble_factors[3]")
            .assert_err(
                &small()
                    .with_reassemble_factors(vec![4.0, 2.0, 1.0, 0.4])
                    .try_to_structure(),
            );
        let mut odd = small();
        odd.fusion_hidden_size = 63;
        ErrorMatcher::constraint()
            .constraint_on(OWNER, "fusion_hidden_size")
            .assert_err(&odd.try_to_structure());
        let mut untapped = small();
        untapped.taps.clear();
        ErrorMatcher::constraint()
            .constraint_on(OWNER, "taps")
            .assert_err(&untapped.try_to_structure());
    }

    /// The output's kind: relative inverse depth, or metres.
    #[test]
    fn test_output_kinds() {
        assert_eq!(
            DepthAnythingOutput::Relative.depth_kind(),
            DepthKind::RelativeInverse
        );
        assert_eq!(
            DepthAnythingOutput::Metric { max_depth: 80.0 }.depth_kind(),
            DepthKind::Metric
        );
    }
}
