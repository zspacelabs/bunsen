// Depth Anything's policy: a DINOv2 encoder under DPT's neck and depth head,
// lowered to the generic dense model.

use alloc::{
    format,
    string::ToString,
    vec,
    vec::Vec,
};
use core::ops::Range;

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
            attention::FrameSelfAttentionConfig,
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
///
/// ## Architecture
#[doc = architecture_doc!("depth_anything/summary")]
///
/// See [Depth Anything][mp:depth_anything] for the rest: DPT, the releases
/// from V1 to Video Depth Anything, and the output among the policy's three
/// choices.
///
/// [mp:dense_heads]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html
/// [mp:dense_prediction_algebra]: https://zspacelabs.ai/bunsen/book/modelopedia/dense-algebra.html
/// [mp:depth_anything]: https://zspacelabs.ai/bunsen/book/modelopedia/f-depth-anything.html
/// [mp:depth_outputs]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html
/// [mp:frame_attention]: https://zspacelabs.ai/bunsen/book/modelopedia/d-frames.html
/// [mp:pyramid_fusion]: https://zspacelabs.ai/bunsen/book/modelopedia/d-pyramid.html
/// [ref:ranftl2021dpt]: https://arxiv.org/abs/2103.13413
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

    /// Metric depth with no largest depth: the last conv through a `ReLU`, as
    /// [`Relative`](Self::Relative)'s, its map in metres
    /// ([`DepthKind::Metric`]). Metric Video Depth Anything's head: Video
    /// Depth Anything's, trained to metres.
    MetricRelu,
}

impl DepthAnythingOutput {
    /// What the depth map holds.
    pub fn depth_kind(&self) -> DepthKind {
        match self {
            Self::Relative => DepthKind::RelativeInverse,
            Self::Metric { .. } | Self::MetricRelu => DepthKind::Metric,
        }
    }
}

/// The frames of one clip a Video Depth Anything model reads: upstream's
/// window (`num_frames`, `INFER_LEN`).
pub const VIDEO_DEPTH_ANYTHING_FRAMES: usize = 32;

/// The images per chunk upstream's head runs its finest levels in
/// (`micro_batch_size`): the default `chunk` of a video driver's
/// [`forward_chunked`](crate::blocks::images::models::dense_prediction::DensePredictionModel::forward_chunked).
pub const VIDEO_DEPTH_ANYTHING_FRAME_CHUNK: usize = 4;

/// The heads of each frame attention of a Video Depth Anything model.
const TEMPORAL_HEADS: usize = 8;

/// A Depth Anything model's temporal policy: Video Depth Anything's frame
/// attention ([Chen et al. 2025][ref:chen2025vda]).
///
/// Its batch is clips of [`frames`](Self::frames) images, clip by clip, and
/// a [`FrameSelfAttention`](crate::blocks::images::attention::FrameSelfAttention)
/// of 8 heads (one layer of two attentions, a gated `GELU` feed-forward of
/// four times the width, a group norm of 32 first) mixes each clip's frames
/// at four sites of the fusion: the two coarsest levels' laterals first,
/// before their `3x3` convs, then the carry of the fusion steps into the
/// next two levels, after its resize, before the add.
///
/// ## Architecture
#[doc = architecture_doc!("depth_anything/summary")]
///
/// See [Depth Anything][mp:depth_anything] for the rest: DPT, the releases
/// from V1 to Video Depth Anything, and why Video Depth Anything trains its
/// head alone.
///
/// [mp:dense_heads]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html
/// [mp:dense_prediction_algebra]: https://zspacelabs.ai/bunsen/book/modelopedia/dense-algebra.html
/// [mp:depth_anything]: https://zspacelabs.ai/bunsen/book/modelopedia/f-depth-anything.html
/// [mp:depth_outputs]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html
/// [mp:frame_attention]: https://zspacelabs.ai/bunsen/book/modelopedia/d-frames.html
/// [mp:pyramid_fusion]: https://zspacelabs.ai/bunsen/book/modelopedia/d-pyramid.html
/// [ref:chen2025vda]: https://arxiv.org/abs/2501.12375
/// [ref:ranftl2021dpt]: https://arxiv.org/abs/2103.13413
#[derive(Config, Debug, PartialEq)]
pub struct DepthAnythingTemporalConfig {
    /// The frames of one clip (`num_frames`; its position tables' rows):
    /// [`VIDEO_DEPTH_ANYTHING_FRAMES`] by default.
    #[config(default = "VIDEO_DEPTH_ANYTHING_FRAMES")]
    pub frames: usize,
}

impl DepthAnythingTemporalConfig {
    /// The frame attention over `channels`.
    pub fn frame_attention(
        &self,
        channels: usize,
    ) -> FrameSelfAttentionConfig {
        FrameSelfAttentionConfig::new(channels, TEMPORAL_HEADS, self.frames)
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
/// - **Frame attention**, under [`temporal`](Self::temporal) (Video Depth
///   Anything): see [`DepthAnythingTemporalConfig`].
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
///   [`Relative`](DepthAnythingOutput::Relative) and
///   [`MetricRelu`](DepthAnythingOutput::MetricRelu); for
///   [`Metric`](DepthAnythingOutput::Metric), a `Sigmoid`, then a fixed scale
///   by its `max_depth` ([`MapScale2d`](crate::blocks::maps::MapScale2d)), the
///   map in metres.
///
/// ## Architecture
#[doc = architecture_doc!("depth_anything/summary")]
///
/// See [Depth Anything][mp:depth_anything] for the rest: DPT, the releases
/// from V1 to Video Depth Anything, and the policy's three choices: size,
/// output and frames.
///
/// [mp:dense_heads]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html
/// [mp:dense_prediction_algebra]: https://zspacelabs.ai/bunsen/book/modelopedia/dense-algebra.html
/// [mp:depth_anything]: https://zspacelabs.ai/bunsen/book/modelopedia/f-depth-anything.html
/// [mp:depth_outputs]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html
/// [mp:frame_attention]: https://zspacelabs.ai/bunsen/book/modelopedia/d-frames.html
/// [mp:pyramid_fusion]: https://zspacelabs.ai/bunsen/book/modelopedia/d-pyramid.html
/// [ref:ranftl2021dpt]: https://arxiv.org/abs/2103.13413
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

    /// Video Depth Anything's frame attention, over clips of frames; `None`
    /// for a model of single images (Depth Anything V2). A temporal model's
    /// head ends in a `ReLU`: its output is
    /// [`Relative`](DepthAnythingOutput::Relative), or
    /// [`MetricRelu`](DepthAnythingOutput::MetricRelu) (Metric Video Depth
    /// Anything).
    #[config(default = "None")]
    pub temporal: Option<DepthAnythingTemporalConfig>,
}

/// The policy's name, in its errors.
const OWNER: &str = "DepthAnythingContractConfig";

impl DepthAnythingContractConfig {
    /// The fusion steps (of its one pass) whose carry is a frame attention
    /// under [`temporal`](Self::temporal): the two coarsest, into levels
    /// `n - 2` and `n - 3`.
    const TEMPORAL_STEPS: Range<usize> = 0..2;

    /// The card's depth data: the [`output`](Self::output)'s kind in
    /// [`DEPTH_ANYTHING_SET`], resized to the source bicubically, half-pixel
    /// (`SourceMapResize::bicubic(false)`), as `transformers`'
    /// `post_process_depth_estimation` resizes it; under
    /// [`temporal`](Self::temporal), bilinearly, corner-aligned
    /// (`SourceMapResize::bilinear(true)`), as Video Depth Anything's
    /// `infer_video_depth` resizes it.
    pub fn depth_card(&self) -> ImageDepthCard {
        let resize = match self.temporal {
            None => SourceMapResize::bicubic(false),
            Some(_) => SourceMapResize::bilinear(true),
        };
        ImageDepthCard::new(DEPTH_ANYTHING_SET, self.output.depth_kind()).with_resize(resize)
    }

    /// The levels whose laterals open with a frame attention under
    /// [`temporal`](Self::temporal): the two coarsest.
    fn temporal_laterals(&self) -> Range<usize> {
        let n = self.neck_hidden_sizes.len();
        n.saturating_sub(2)..n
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

    /// DPT's fusion of the reassembled levels to `f` channels each, with
    /// the [`temporal`](Self::temporal) policy's frame attentions.
    fn fusion(&self) -> PyramidFusionConfig {
        let f = self.fusion_hidden_size;
        let out_conv = || MapStep2dConfig::Conv(biased_conv([f, f], 1, 1, None));
        let frame_attention = |channels: usize, at: bool| {
            self.temporal
                .as_ref()
                .filter(|_| at)
                .map(|t| MapStep2dConfig::FrameAttention(t.frame_attention(channels)))
        };
        let coarsest = self.neck_hidden_sizes.len() - 1;
        let laterals = self
            .neck_hidden_sizes
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let mut steps: Vec<MapStep2dConfig> =
                    frame_attention(c, self.temporal_laterals().contains(&i))
                        .into_iter()
                        .collect();
                steps.push(MapStep2dConfig::Conv(ConvBlock2dConfig::padded(
                    [c, f],
                    3,
                    1,
                )));
                steps.push(residual_conv_unit(f));
                if i == coarsest {
                    steps.push(out_conv());
                }
                MapSeq2dConfig::new(steps)
            })
            .collect();
        let step = |j: usize| {
            PyramidStepConfig::new(
                PyramidResampleConfig::Resize(PyramidResizeConfig::new(
                    PyramidResizeTarget::Neighbour,
                    InterpolateMode::Linear {
                        coordinate_transform:
                            burn::tensor::ops::CoordinateTransformMode::AlignCorners,
                    },
                )),
                MapSeq2dConfig::new(vec![residual_conv_unit(f), out_conv()]),
            )
            .with_merge(PyramidMerge::Add)
            .with_carry(
                frame_attention(f, Self::TEMPORAL_STEPS.contains(&j))
                    .map(|a| MapSeq2dConfig::new(vec![a])),
            )
        };
        PyramidFusionConfig::new(
            self.neck_hidden_sizes.clone(),
            vec![PyramidPassConfig::new(
                PyramidDirection::TopDown,
                (0..coarsest).map(step).collect(),
            )],
        )
        .with_laterals(laterals)
    }

    /// DPT's depth head over the fused levels, `f` channels each.
    fn head(&self) -> PyramidMapHeadConfig {
        let (f, hidden) = (self.fusion_hidden_size, self.head_hidden_size);
        let half = f / 2;
        let (out_act, scale) = match self.output {
            DepthAnythingOutput::Relative | DepthAnythingOutput::MetricRelu => {
                (BunsenActivationConfig::Relu, None)
            }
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
                        .with_mode(InterpolateMode::Linear {
                            coordinate_transform:
                                burn::tensor::ops::CoordinateTransformMode::AlignCorners,
                        }),
                ),
                plain_convs(vec![biased_conv([f, half], 3, 1, None)]),
            ),
            PyramidMapStageConfig::new(
                PyramidResampleConfig::Resize(PyramidResizeConfig::new(
                    PyramidResizeTarget::Input,
                    InterpolateMode::Linear {
                        coordinate_transform:
                            burn::tensor::ops::CoordinateTransformMode::AlignCorners,
                    },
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
    /// a zero head width, a metric output's `max_depth` that is not
    /// positive and finite, or, under [`temporal`](Self::temporal), fewer
    /// than 3 taps, no frames, or a [`Metric`](DepthAnythingOutput::Metric)
    /// output (a sigmoid head); as the encoder's lowering and the structure's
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
        if let Some(temporal) = &self.temporal {
            if self.taps.len() < 3 {
                return Err(ConstraintError::custom(
                    OWNER,
                    "taps",
                    format!(
                        "{} taps: a temporal model's frame attention sits at its two coarsest \
                         levels and the two steps below them, so at least 3",
                        self.taps.len()
                    ),
                )
                .into());
            }
            if temporal.frames == 0 {
                return Err(ConstraintError::zero_or_empty(OWNER, "temporal.frames").into());
            }
            if let DepthAnythingOutput::Metric { .. } = self.output {
                return Err(ConstraintError::custom(
                    OWNER,
                    "output",
                    "a temporal model's head is Video Depth Anything's: its last conv through a \
                     ReLU (Relative, or MetricRelu for metres), not a sigmoid (Metric)",
                )
                .into());
            }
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
        blocks::{
            images::{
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
            maps::MapSeq2dMeta,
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

    /// A `ReLU` metric head is the relative head, its map in metres: its last
    /// conv through a `ReLU`, no scale. With or without frame attention (the
    /// metric Video Depth Anything rows, and the head alone); a temporal
    /// one's map resizes to the source bilinearly, corner-aligned.
    #[test]
    fn test_metric_relu_lowering() {
        for temporal in [None, Some(DepthAnythingTemporalConfig::new())] {
            let policy = small()
                .with_output(DepthAnythingOutput::MetricRelu)
                .with_temporal(temporal.clone());
            let structure = policy.try_to_structure().unwrap();
            expect_variant!(
                let [DenseHeadConfig::Map(head)] = structure.heads.as_slice(),
                "one map head",
            );
            assert_eq!(head.try_out_channels().unwrap(), 1);
            expect_variant!(
                let [MapStep2dConfig::Conv(_), MapStep2dConfig::Conv(conv)] =
                    head.stages.last().unwrap().refine.steps.as_slice(),
                "a conv and a ReLU conv",
            );
            assert!(matches!(conv.act, Some(BunsenActivationConfig::Relu)));
            let relative = small()
                .with_temporal(temporal.clone())
                .try_to_structure()
                .unwrap();
            assert_eq!(format!("{structure:?}"), format!("{relative:?}"));
            let card = policy.depth_card();
            assert_eq!(card.kind, DepthKind::Metric);
            let resize = match temporal {
                None => SourceMapResize::bicubic(false),
                Some(_) => SourceMapResize::bilinear(true),
            };
            assert_eq!(card.resize, resize);
        }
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

    /// A temporal model mixes clips of 32 frames: a frame attention opens
    /// the two coarsest laterals (at their widths) and is the carry of the
    /// fusion's first two steps (at the fusion's width); the rest is DPT's.
    /// Its map resizes to the source bilinearly, corner-aligned.
    #[test]
    fn test_temporal_lowering() {
        let temporal = small().with_temporal(Some(DepthAnythingTemporalConfig::new()));
        let structure = temporal.try_to_structure().unwrap();
        assert_eq!(structure.try_frames().unwrap(), Some(32));
        let opened: Vec<Option<usize>> = structure
            .fusion
            .laterals
            .iter()
            .map(|l| match &l.steps[0] {
                MapStep2dConfig::FrameAttention(a) => Some(a.channels),
                _ => None,
            })
            .collect();
        assert_eq!(opened, [None, None, Some(192), Some(384)]);
        let carried: Vec<Option<usize>> = structure.fusion.passes[0]
            .steps
            .iter()
            .map(|s| {
                s.carry.as_ref().map(|c| {
                    expect_variant!(
                        let [MapStep2dConfig::FrameAttention(a)] = c.steps.as_slice(),
                        "one frame attention",
                    );
                    assert_eq!((a.heads, a.frames), (8, 32));
                    a.channels
                })
            })
            .collect();
        assert_eq!(carried, [Some(64), Some(64), None]);
        assert_eq!(temporal.depth_card().kind, DepthKind::RelativeInverse);
        assert_eq!(
            temporal.depth_card().resize,
            SourceMapResize::bilinear(true)
        );
        assert_eq!(
            small().try_to_structure().unwrap().try_frames().unwrap(),
            None
        );
        let windows: Vec<usize> = structure
            .fusion
            .laterals
            .iter()
            .flat_map(|l| l.frame_windows())
            .collect();
        assert_eq!(windows, [32, 32]);
    }

    /// A temporal policy is refused with fewer than 3 taps, no frames, or a
    /// sigmoid metric head.
    #[test]
    fn test_temporal_refusals() {
        let temporal = || small().with_temporal(Some(DepthAnythingTemporalConfig::new()));
        let mut short = temporal();
        short.taps.truncate(2);
        short.neck_hidden_sizes.truncate(2);
        short.reassemble_factors.truncate(2);
        ErrorMatcher::constraint()
            .constraint_on(OWNER, "taps")
            .assert_err(&short.try_to_structure());
        ErrorMatcher::constraint()
            .constraint_on(OWNER, "temporal.frames")
            .assert_err(
                &small()
                    .with_temporal(Some(DepthAnythingTemporalConfig::new().with_frames(0)))
                    .try_to_structure(),
            );
        ErrorMatcher::constraint()
            .constraint_on(OWNER, "output")
            .assert_err(
                &temporal()
                    .with_output(DepthAnythingOutput::Metric { max_depth: 20.0 })
                    .try_to_structure(),
            );
    }

    /// The output's kind: relative inverse depth, or metres (a sigmoid head's
    /// and a `ReLU` one's).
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
        assert_eq!(
            DepthAnythingOutput::MetricRelu.depth_kind(),
            DepthKind::Metric
        );
    }
}
