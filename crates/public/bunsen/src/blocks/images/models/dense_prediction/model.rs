//! The dense prediction model: its meta, its heads, its backbone and the model.

use alloc::{
    format,
    vec,
    vec::Vec,
};

use burn::{
    config::Config,
    module::Module,
    prelude::Tensor,
    tensor::{
        Device,
        FloatDType,
    },
};
use num_rational::Ratio;

use super::{
    VisionEncoderDenseBackbone,
    VisionEncoderDenseBackboneConfig,
    VisionEncoderDenseBackboneMeta,
};
use crate::{
    blocks::images::{
        heads::{
            PyramidMapHead,
            PyramidMapHeadConfig,
            PyramidMapHeadMeta,
            PyramidTowerHead,
            PyramidTowerHeadConfig,
            PyramidTowerHeadMeta,
        },
        models::conv_net::{
            ConvNetMeta,
            ConvNetModel,
            ConvNetStructureConfig,
        },
        pyramid::{
            PyramidFusion,
            PyramidFusionConfig,
            PyramidFusionMeta,
            PyramidReassemble,
            PyramidReassembleConfig,
            PyramidReassembleMeta,
        },
    },
    burner::module::{
        CoercesInput,
        InputDTypes,
        ModuleInit,
    },
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
};

/// [`DensePredictionModel`] Meta: the image it reads and the pyramid it
/// predicts on, read from its backbone's feature maps, its taps and its
/// heads.
///
/// Strides are exact rationals, `[height, width]`: a map's stride is the
/// input's size over the map's. The backbone's are whole numbers; a level's
/// or a set's may be a fraction (a map at twice the resolution of a stride-7
/// level is at stride `7/2`). A level's stride is nominal where a
/// reassemble's downsample rounds an odd side (a padded stride-2 conv takes
/// 37 rows to 19: stride 28 is nominal at 518).
///
/// Implemented by [`DensePredictionStructureConfig`] and
/// [`DensePredictionModel`].
pub trait DensePredictionMeta {
    /// The image channels the backbone takes.
    fn in_channels(&self) -> usize;

    /// The multiple each side of the input must be, `[height, width]`: the
    /// backbone's ([`DenseBackboneConfig::input_multiple`]).
    fn input_multiple(&self) -> [usize; 2];

    /// The backbone feature maps the fusion reads, finest first: indices
    /// into its feature maps (a conv net's
    /// [`stage_maps`](ConvNetModel::stage_maps): 0 the stem, `i + 1` stage
    /// `i`; a vision encoder's transformer layers: `i` layer `i`).
    fn taps(&self) -> Vec<usize>;

    /// Each backbone feature map's channels and total stride, `[height,
    /// width]`, in its order.
    fn backbone_maps(&self) -> Vec<(usize, [usize; 2])>;

    /// The reassemble's meta, between the taps and the fusion; `None` when
    /// the taps are the levels.
    fn reassemble_meta(&self) -> Option<&dyn PyramidReassembleMeta>;

    /// The fusion's meta.
    fn fusion_meta(&self) -> &dyn PyramidFusionMeta;

    /// The heads' metas, in order.
    fn head_metas(&self) -> Vec<&dyn DenseHeadMeta>;

    /// Each level's stride, `[height, width]`, finest first: the backbone's
    /// total stride at its tap, times the reassemble's
    /// [stride scale](PyramidReassembleMeta::try_stride_scales) for it when
    /// there is one (a x4 upsample of a stride-14 tap is at `7/2`).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, for a tap past the backbone's feature
    /// maps, a reassemble of other than one level per tap, or a reassemble
    /// level with no exact stride scale (under a `reassemble` frame).
    fn try_level_strides(&self) -> BunsenResult<Vec<[Ratio<usize>; 2]>> {
        let maps = self.backbone_maps();
        let strides = self
            .taps()
            .iter()
            .enumerate()
            .map(|(i, &tap)| {
                maps.get(tap)
                    .map(|&(_, stride)| stride.map(Ratio::from))
                    .ok_or_else(|| {
                        ConstraintError::out_of_range(
                            "DensePredictionStructureConfig",
                            format!("taps[{i}]"),
                            tap,
                            format!("< {} (the backbone's feature maps)", maps.len()),
                        )
                        .into()
                    })
            })
            .collect::<BunsenResult<Vec<_>>>()?;
        let Some(reassemble) = self.reassemble_meta() else {
            return Ok(strides);
        };
        let scales = reassemble.try_stride_scales().context("reassemble")?;
        if scales.len() != strides.len() {
            return Err(ConstraintError::new(
                "DensePredictionStructureConfig",
                "reassemble.levels",
                Rule::Relation {
                    lhs: (
                        "the reassemble's levels".into(),
                        format!("{}", scales.len()),
                    ),
                    op: "==",
                    rhs: ("taps".into(), format!("{}", strides.len())),
                },
            )
            .into());
        }
        Ok(strides
            .into_iter()
            .zip(scales)
            .map(|([h, w], [sh, sw])| [h * sh, w * sw])
            .collect())
    }

    /// The frames of one clip, when the model mixes a clip's frames: the
    /// window its fusion's frame attentions take
    /// ([`PyramidFusionMeta::try_frames`]). Its batch is then clips of that
    /// many images, clip by clip; `None` for a model of single images.
    ///
    /// # Errors
    ///
    /// As [`PyramidFusionMeta::try_frames`], under a `fusion` frame: two
    /// frame attentions of other windows.
    fn try_frames(&self) -> BunsenResult<Option<usize>> {
        self.fusion_meta().try_frames().context("fusion")
    }

    /// The heads' sets' names, in order: each head's, in the heads' order.
    fn set_names(&self) -> Vec<&str> {
        self.head_metas()
            .into_iter()
            .flat_map(|h| h.set_names())
            .collect()
    }

    /// Each set's output channels per map: `[set][map]`.
    ///
    /// # Errors
    ///
    /// As [`DenseHeadMeta::try_out_channels`], for a head's.
    fn try_out_channels(&self) -> BunsenResult<Vec<Vec<usize>>> {
        let mut out = Vec::new();
        for (i, head) in self.head_metas().into_iter().enumerate() {
            out.extend(
                head.try_out_channels()
                    .with_context(|| format!("heads[{i}]"))?,
            );
        }
        Ok(out)
    }

    /// Each set's maps' strides, `[height, width]`: `[set][map]`. A tower
    /// set's are the levels'; a map head's one map's is the finest level's
    /// through its stages ([`DenseHeadMeta::try_set_strides`]).
    ///
    /// # Errors
    ///
    /// As [`try_level_strides`](Self::try_level_strides), and as
    /// [`DenseHeadMeta::try_set_strides`], for a head's.
    fn try_set_strides(&self) -> BunsenResult<Vec<Vec<[Ratio<usize>; 2]>>> {
        let strides = self.try_level_strides()?;
        let mut out = Vec::new();
        for (i, head) in self.head_metas().into_iter().enumerate() {
            out.extend(
                head.try_set_strides(&strides)
                    .with_context(|| format!("heads[{i}]"))?,
            );
        }
        Ok(out)
    }
}

/// A dense head's own Meta, by its kind: what a [`DenseHeadMeta`] reads.
#[derive(Clone, Copy)]
pub enum DenseHeadMetaRef<'a> {
    /// Per-level towers, in named sets.
    Towers(&'a dyn PyramidTowerHeadMeta),

    /// One map, from the levels collapsed into the finest.
    Map(&'a dyn PyramidMapHeadMeta),

    /// A fusion of its own, then heads over its levels.
    Fused(&'a dyn FusedDenseHeadMeta),
}

/// [`DenseHead`] Meta: the levels a head reads and the sets it returns,
/// read from its kind's own Meta.
///
/// Implemented by [`DenseHeadConfig`] and [`DenseHead`].
pub trait DenseHeadMeta {
    /// The head's kind's own Meta.
    fn head_meta(&self) -> DenseHeadMetaRef<'_>;

    /// The level channels the head reads, finest first.
    fn in_channels(&self) -> Vec<usize> {
        match self.head_meta() {
            DenseHeadMetaRef::Towers(h) => h.in_channels(),
            DenseHeadMetaRef::Map(h) => h.in_channels(),
            DenseHeadMetaRef::Fused(h) => h.fusion_meta().in_channels(),
        }
    }

    /// Its sets' names, in order: a tower head's sets', a map head's one
    /// map's name, a fused head's heads' sets' in turn.
    fn set_names(&self) -> Vec<&str> {
        match self.head_meta() {
            DenseHeadMetaRef::Towers(h) => h.set_names(),
            DenseHeadMetaRef::Map(h) => vec![h.name()],
            DenseHeadMetaRef::Fused(h) => h
                .head_metas()
                .into_iter()
                .flat_map(|m| m.set_names())
                .collect(),
        }
    }

    /// Its sets' channels per map: `[set][map]`.
    ///
    /// # Errors
    ///
    /// As [`PyramidMapHeadMeta::try_out_channels`], for a map head, under a
    /// frame naming it in a fused head.
    fn try_out_channels(&self) -> BunsenResult<Vec<Vec<usize>>> {
        Ok(match self.head_meta() {
            DenseHeadMetaRef::Towers(h) => h.out_channels(),
            DenseHeadMetaRef::Map(h) => vec![vec![h.try_out_channels()?]],
            DenseHeadMetaRef::Fused(h) => {
                let mut out = Vec::new();
                for (i, head) in h.head_metas().into_iter().enumerate() {
                    out.extend(
                        head.try_out_channels()
                            .with_context(|| format!("heads[{i}]"))?,
                    );
                }
                out
            }
        })
    }

    /// Its sets' strides per map, `[set][map]`, given the levels'
    /// `strides`, finest first: a tower set's are the levels'; a map head's
    /// one map's is the finest level's through its stages
    /// ([`PyramidMapHeadMeta::try_map_stride`]: over each upsample factor,
    /// exactly, a fraction when the factor does not divide it; `[1, 1]` from
    /// a resize to the input's size); a fused head's heads' are theirs over
    /// the same strides (a fusion keeps each level's resolution).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, when a map head has no levels' strides, a
    /// collapse step's upsample does not take its level's stride to the
    /// finest level's, or a stage's resample is neither an exact upsample
    /// nor a resize to the input's size; under a frame naming the head in a
    /// fused head.
    fn try_set_strides(
        &self,
        strides: &[[Ratio<usize>; 2]],
    ) -> BunsenResult<Vec<Vec<[Ratio<usize>; 2]>>> {
        Ok(match self.head_meta() {
            DenseHeadMetaRef::Towers(h) => h.set_names().iter().map(|_| strides.to_vec()).collect(),
            DenseHeadMetaRef::Fused(h) => {
                let mut out = Vec::new();
                for (i, head) in h.head_metas().into_iter().enumerate() {
                    out.extend(
                        head.try_set_strides(strides)
                            .with_context(|| format!("heads[{i}]"))?,
                    );
                }
                out
            }
            DenseHeadMetaRef::Map(h) => {
                let finest = strides
                    .first()
                    .ok_or_else(|| ConstraintError::zero_or_empty("DenseHead", "strides"))?;
                for (i, resample) in h.collapse_resample_metas().into_iter().enumerate() {
                    let level = strides.get(i + 1);
                    let factor = resample.upsample_factor();
                    let fits = match (level, factor) {
                        (Some(level), Some(f)) => *level == [finest[0] * f[0], finest[1] * f[1]],
                        _ => false,
                    };
                    if !fits {
                        return Err(ConstraintError::custom(
                            "DenseHead",
                            format!("collapse[{i}]"),
                            format!(
                                "the collapse step's upsample {factor:?} does not take level {}'s \
                                 stride {level:?} to the finest level's {finest:?}",
                                i + 1
                            ),
                        )
                        .into());
                    }
                }
                vec![vec![h.try_map_stride(*finest)?]]
            }
        })
    }
}

/// [`FusedDenseHead`] Meta: its fusion and its heads, read from its parts.
///
/// Implemented by [`FusedDenseHeadConfig`] and [`FusedDenseHead`].
pub trait FusedDenseHeadMeta {
    /// The fusion over the levels it reads.
    fn fusion_meta(&self) -> &dyn PyramidFusionMeta;

    /// The heads' metas, in order.
    fn head_metas(&self) -> Vec<&dyn DenseHeadMeta>;
}

/// [`FusedDenseHead`] Config.
///
/// Implements [`FusedDenseHeadMeta`].
#[derive(Config, Debug)]
pub struct FusedDenseHeadConfig {
    /// The fusion over the levels the head reads.
    pub fusion: PyramidFusionConfig,

    /// The heads over the fusion's levels, in order.
    pub heads: Vec<DenseHeadConfig>,
}

impl FusedDenseHeadConfig {
    /// Validates the head: the fusion valid; at least one head, each valid
    /// and reading the fusion's output levels.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause.
    pub fn try_validate(&self) -> BunsenResult<()> {
        const OWNER: &str = "FusedDenseHeadConfig";
        let levels = self.fusion.try_out_channels().context("fusion")?;
        if self.heads.is_empty() {
            return Err(ConstraintError::zero_or_empty(OWNER, "heads").into());
        }
        for (i, head) in self.heads.iter().enumerate() {
            head.try_validate().with_context(|| format!("heads[{i}]"))?;
            let head_in = head.in_channels();
            if levels != head_in {
                return Err(ConstraintError::new(
                    OWNER,
                    format!("heads[{i}].in_channels"),
                    Rule::Relation {
                        lhs: ("the fusion's out_channels".into(), format!("{levels:?}")),
                        op: "==",
                        rhs: (format!("heads[{i}].in_channels"), format!("{head_in:?}")),
                    },
                )
                .into());
            }
        }
        Ok(())
    }
}

impl FusedDenseHeadMeta for FusedDenseHeadConfig {
    fn fusion_meta(&self) -> &dyn PyramidFusionMeta {
        &self.fusion
    }

    fn head_metas(&self) -> Vec<&dyn DenseHeadMeta> {
        self.heads.iter().map(|h| h as &dyn DenseHeadMeta).collect()
    }
}

impl ModuleInit<FusedDenseHead> for FusedDenseHeadConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<FusedDenseHead> {
        self.try_validate()?;
        Ok(FusedDenseHead {
            fusion: self.fusion.try_init(device).context("fusion")?,
            heads: self
                .heads
                .iter()
                .enumerate()
                .map(|(i, h)| h.try_init(device).with_context(|| format!("heads[{i}]")))
                .collect::<BunsenResult<_>>()?,
        })
    }
}

/// A head with a fusion of its own: a [`PyramidFusion`] over the levels it
/// reads, then heads over the fusion's levels, their sets in turn. A depth
/// head with a feature pyramid network of its own after the model's fusion
/// is one, over a map head.
///
/// Built by [`FusedDenseHeadConfig`].
/// Implements [`FusedDenseHeadMeta`].
#[derive(Module, Debug)]
pub struct FusedDenseHead {
    /// The fusion.
    pub fusion: PyramidFusion,

    /// The heads, in order.
    pub heads: Vec<DenseHead>,
}

impl FusedDenseHeadMeta for FusedDenseHead {
    fn fusion_meta(&self) -> &dyn PyramidFusionMeta {
        &self.fusion
    }

    fn head_metas(&self) -> Vec<&dyn DenseHeadMeta> {
        self.heads.iter().map(|h| h as &dyn DenseHeadMeta).collect()
    }
}

impl FusedDenseHead {
    /// Its heads' raw maps over the fusion of `levels`, finest first:
    /// `[set][map]`, each head's sets in turn.
    ///
    /// # Arguments
    ///
    /// - `levels`: one `[batch, channels, height, width]` map per level, finest
    ///   first.
    /// - `input_size`: the input image's `[height, width]`, as
    ///   [`DenseHead::forward`]'s.
    pub fn forward(
        &self,
        levels: Vec<Tensor<4>>,
        input_size: [usize; 2],
    ) -> Vec<Vec<Tensor<4>>> {
        let levels = self.fusion.forward(levels);
        self.heads
            .iter()
            .flat_map(|h| h.forward(levels.clone(), input_size))
            .collect()
    }
}

/// [`DenseHead`] Config: one head over the fused levels.
///
/// Implements [`DenseHeadMeta`].
// A few per model: the variants' size gap costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
#[derive(Config, Debug)]
pub enum DenseHeadConfig {
    /// Per-level towers, in named sets.
    Towers(PyramidTowerHeadConfig),

    /// One map, from the levels collapsed into the finest.
    Map(PyramidMapHeadConfig),

    /// A fusion of its own, then heads over its levels.
    Fused(FusedDenseHeadConfig),
}

impl DenseHeadConfig {
    /// The head's towers, when it is a tower head.
    pub fn as_towers(&self) -> Option<&PyramidTowerHeadConfig> {
        match self {
            Self::Towers(c) => Some(c),
            _ => None,
        }
    }

    /// The head's map, when it is a map head.
    pub fn as_map(&self) -> Option<&PyramidMapHeadConfig> {
        match self {
            Self::Map(c) => Some(c),
            _ => None,
        }
    }

    /// The head's fusion and heads, when it is a fused head.
    pub fn as_fused(&self) -> Option<&FusedDenseHeadConfig> {
        match self {
            Self::Fused(c) => Some(c),
            _ => None,
        }
    }

    /// Checks it is valid.
    fn try_validate(&self) -> BunsenResult<()> {
        match self {
            Self::Towers(c) => c.try_validate(),
            Self::Map(c) => c.try_validate(),
            Self::Fused(c) => c.try_validate(),
        }
    }
}

impl DenseHeadMeta for DenseHeadConfig {
    fn head_meta(&self) -> DenseHeadMetaRef<'_> {
        match self {
            Self::Towers(c) => DenseHeadMetaRef::Towers(c),
            Self::Map(c) => DenseHeadMetaRef::Map(c),
            Self::Fused(c) => DenseHeadMetaRef::Fused(c),
        }
    }
}

impl ModuleInit<DenseHead> for DenseHeadConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<DenseHead> {
        Ok(match self {
            Self::Towers(c) => DenseHead::Towers(c.try_init(device)?),
            Self::Map(c) => DenseHead::Map(c.try_init(device)?),
            Self::Fused(c) => DenseHead::Fused(c.try_init(device)?),
        })
    }
}

/// One head of a [`DensePredictionModel`]: what it predicts from the fused
/// levels, as named sets of raw maps.
///
/// Built by [`DenseHeadConfig`].
/// Implements [`DenseHeadMeta`].
// A few per model: the variants' size gap costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
#[derive(Module, Debug)]
pub enum DenseHead {
    /// Per-level towers, in named sets.
    Towers(PyramidTowerHead),

    /// One map, from the levels collapsed into the finest.
    Map(PyramidMapHead),

    /// A fusion of its own, then heads over its levels.
    Fused(FusedDenseHead),
}

impl DenseHeadMeta for DenseHead {
    fn head_meta(&self) -> DenseHeadMetaRef<'_> {
        match self {
            Self::Towers(h) => DenseHeadMetaRef::Towers(h),
            Self::Map(h) => DenseHeadMetaRef::Map(h),
            Self::Fused(h) => DenseHeadMetaRef::Fused(h),
        }
    }
}

impl DenseHead {
    /// Its raw maps over the fused `levels`, finest first: `[set][map]`.
    ///
    /// # Arguments
    ///
    /// - `levels`: one `[batch, channels, height, width]` map per level, finest
    ///   first.
    /// - `input_size`: the input image's `[height, width]`, the size a map
    ///   head's resize to the input's size returns
    ///   ([`PyramidMapHead::forward`]); a tower head does not read it.
    pub fn forward(
        &self,
        levels: Vec<Tensor<4>>,
        input_size: [usize; 2],
    ) -> Vec<Vec<Tensor<4>>> {
        match self {
            Self::Towers(h) => h.forward(levels),
            Self::Map(h) => vec![vec![h.forward(levels, input_size)]],
            Self::Fused(h) => h.forward(levels, input_size),
        }
    }
}

/// [`DenseBackbone`] Config.
// A few per model: the variants' size gap costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
#[derive(Config, Debug)]
pub enum DenseBackboneConfig {
    /// A conv net, headless: its stem and stages.
    ConvNet(ConvNetStructureConfig),

    /// A vision encoder, headless: each transformer layer's patch tokens as
    /// a map; at its own image size, or any multiple of its patch size when
    /// its position table resamples.
    VisionEncoder(VisionEncoderDenseBackboneConfig),
}

impl DenseBackboneConfig {
    /// Each feature map's channels and total stride, in order: a conv net's
    /// as `stage_maps` returns them; a vision encoder's one per layer.
    fn feature_maps(&self) -> Vec<(usize, [usize; 2])> {
        match self {
            Self::ConvNet(c) => c.stage_map_shapes(),
            Self::VisionEncoder(c) => c.feature_maps(),
        }
    }

    /// The image channels.
    fn in_channels(&self) -> usize {
        match self {
            Self::ConvNet(c) => ConvNetMeta::in_channels(c),
            Self::VisionEncoder(c) => VisionEncoderDenseBackboneMeta::in_channels(c),
        }
    }

    /// The multiple each side of the input must be, `[height, width]`, so
    /// every feature map is a whole fraction of it: a conv net's coarsest
    /// stride (its last stage map's); a vision encoder's patch stride
    /// ([`VisionEncoderDenseBackboneMeta::input_multiple`]).
    pub fn input_multiple(&self) -> [usize; 2] {
        match self {
            Self::ConvNet(c) => conv_net_input_multiple(c),
            Self::VisionEncoder(c) => c.input_multiple(),
        }
    }

    /// Checks it is valid and only what a dense backbone runs: a conv net
    /// with no pre-pool layers and no classifier; a vision encoder as
    /// [`VisionEncoderDenseBackboneConfig::try_validate`].
    fn try_validate(&self) -> BunsenResult<()> {
        match self {
            Self::ConvNet(c) => c.try_validate_as_backbone(),
            Self::VisionEncoder(c) => c.try_validate(),
        }
    }
}

impl ModuleInit<DenseBackbone> for DenseBackboneConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<DenseBackbone> {
        self.try_validate()?;
        Ok(match self {
            Self::ConvNet(c) => DenseBackbone::ConvNet(c.try_init(device)?),
            Self::VisionEncoder(c) => DenseBackbone::VisionEncoder(c.try_init(device)?),
        })
    }
}

/// A dense model's backbone: images to feature maps at non-decreasing
/// strides.
///
/// Built by [`DenseBackboneConfig`].
// A few per model: the variants' size gap costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
#[derive(Module, Debug)]
pub enum DenseBackbone {
    /// A headless conv net.
    ConvNet(ConvNetModel),

    /// A headless vision encoder.
    VisionEncoder(VisionEncoderDenseBackbone),
}

/// A conv net's input multiple: its coarsest stride, its last stage map's
/// (`[1, 1]` for none).
fn conv_net_input_multiple(net: &dyn ConvNetMeta) -> [usize; 2] {
    net.stage_map_shapes()
        .last()
        .map_or([1, 1], |&(_, stride)| stride)
}

impl DenseBackbone {
    /// Each feature map's channels and total stride.
    fn feature_maps(&self) -> Vec<(usize, [usize; 2])> {
        match self {
            Self::ConvNet(net) => net.stage_map_shapes(),
            Self::VisionEncoder(encoder) => encoder.feature_maps(),
        }
    }

    /// The multiple each side of the input must be, as
    /// [`DenseBackboneConfig::input_multiple`].
    pub fn input_multiple(&self) -> [usize; 2] {
        match self {
            Self::ConvNet(net) => conv_net_input_multiple(net),
            Self::VisionEncoder(encoder) => encoder.input_multiple(),
        }
    }

    /// The feature maps, in order: a conv net's
    /// [`stage_maps`](ConvNetModel::stage_maps); a vision encoder's
    /// [`feature_maps_of`](VisionEncoderDenseBackbone::feature_maps_of), one
    /// per transformer layer.
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]`, in any float dtype:
    ///   cast to the backbone's. A vision encoder takes its own image size, or
    ///   any multiple of its patch size when its position table resamples.
    pub fn feature_maps_of(
        &self,
        images: Tensor<4>,
    ) -> Vec<Tensor<4>> {
        match self {
            Self::ConvNet(net) => net.stage_maps(images),
            Self::VisionEncoder(encoder) => encoder.feature_maps_of(images),
        }
    }

    /// The image channels.
    pub fn in_channels(&self) -> usize {
        match self {
            Self::ConvNet(net) => ConvNetMeta::in_channels(net),
            Self::VisionEncoder(encoder) => VisionEncoderDenseBackboneMeta::in_channels(encoder),
        }
    }

    /// The dtype the backbone computes in.
    pub fn preferred_dtype(&self) -> FloatDType {
        match self {
            Self::ConvNet(net) => net.preferred_dtype(),
            Self::VisionEncoder(encoder) => encoder.preferred_dtype(),
        }
    }
}

/// [`DensePredictionModel`]'s structure: its backbone, taps, reassemble,
/// fusion and heads, step by step.
///
/// The target of its policies'
/// [`ToStructureConfig`](crate::burner::module::ToStructureConfig): the tree
/// for building a model no policy names: edit it, then `init` it. `try_init`
/// checks it ([`try_validate`](Self::try_validate)).
///
/// Implements [`DensePredictionMeta`].
#[derive(Config, Debug)]
pub struct DensePredictionStructureConfig {
    /// The backbone.
    pub backbone: DenseBackboneConfig,

    /// The backbone feature maps the fusion reads, finest first; strictly
    /// increasing indices into its feature maps.
    pub taps: Vec<usize>,

    /// The reassemble of the tapped maps into the levels the fusion reads,
    /// one level per tap (projections, then upsamples or downsamples: maps
    /// of one stride made a pyramid); `None` when the tapped maps are the
    /// levels.
    #[config(default = "None")]
    pub reassemble: Option<PyramidReassembleConfig>,

    /// The fusion over the levels: the tapped maps, or the reassemble's.
    pub fusion: PyramidFusionConfig,

    /// The heads over the fused levels, in order; their sets' names
    /// distinct.
    pub heads: Vec<DenseHeadConfig>,
}

impl DensePredictionStructureConfig {
    /// Validates the model: each part valid; the taps strictly increasing
    /// within the backbone's feature maps; the tapped maps' channels the
    /// reassemble's inputs when there is one; the levels' channels (the
    /// reassemble's outputs, else the tapped maps') the fusion's inputs, and
    /// its outputs every head's; the fusion's frame attentions, if any,
    /// taking one window ([`DensePredictionMeta::try_frames`]); at least one
    /// head, the heads' sets' names distinct.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause.
    pub fn try_validate(&self) -> BunsenResult<()> {
        const OWNER: &str = "DensePredictionStructureConfig";
        self.backbone.try_validate().context("backbone")?;
        let maps = self.backbone.feature_maps();
        if self.taps.is_empty() {
            return Err(ConstraintError::zero_or_empty(OWNER, "taps").into());
        }
        for (i, &tap) in self.taps.iter().enumerate() {
            if tap >= maps.len() {
                return Err(ConstraintError::out_of_range(
                    OWNER,
                    format!("taps[{i}]"),
                    tap,
                    format!("< {} (the backbone's feature maps)", maps.len()),
                )
                .into());
            }
            if i > 0 && tap <= self.taps[i - 1] {
                return Err(ConstraintError::custom(
                    OWNER,
                    "taps",
                    "the taps are strictly increasing: finest first",
                )
                .into());
            }
        }
        let tapped: Vec<usize> = self.taps.iter().map(|&t| maps[t].0).collect();
        let (levels_name, level_channels) = match &self.reassemble {
            None => ("the tapped maps' channels", tapped),
            Some(reassemble) => {
                reassemble.try_validate().context("reassemble")?;
                let reassemble_in = reassemble.in_channels();
                if tapped != reassemble_in {
                    return Err(ConstraintError::new(
                        OWNER,
                        "reassemble.in_channels",
                        Rule::Relation {
                            lhs: ("the tapped maps' channels".into(), format!("{tapped:?}")),
                            op: "==",
                            rhs: (
                                "reassemble.in_channels".into(),
                                format!("{reassemble_in:?}"),
                            ),
                        },
                    )
                    .into());
                }
                (
                    "the reassembled levels' channels",
                    reassemble.try_out_channels().context("reassemble")?,
                )
            }
        };
        let fusion_in = self.fusion.in_channels();
        if level_channels != fusion_in {
            return Err(ConstraintError::new(
                OWNER,
                "fusion.in_channels",
                Rule::Relation {
                    lhs: (levels_name.into(), format!("{level_channels:?}")),
                    op: "==",
                    rhs: ("fusion.in_channels".into(), format!("{fusion_in:?}")),
                },
            )
            .into());
        }
        let levels = self.fusion.try_out_channels().context("fusion")?;
        self.try_frames()?;
        if self.heads.is_empty() {
            return Err(ConstraintError::zero_or_empty(OWNER, "heads").into());
        }
        for (i, head) in self.heads.iter().enumerate() {
            head.try_validate().with_context(|| format!("heads[{i}]"))?;
            let head_in = head.in_channels();
            if levels != head_in {
                return Err(ConstraintError::new(
                    OWNER,
                    format!("heads[{i}].in_channels"),
                    Rule::Relation {
                        lhs: ("the fusion's out_channels".into(), format!("{levels:?}")),
                        op: "==",
                        rhs: (format!("heads[{i}].in_channels"), format!("{head_in:?}")),
                    },
                )
                .into());
            }
        }
        let strides = self.try_level_strides()?;
        for (i, head) in self.heads.iter().enumerate() {
            head.try_set_strides(&strides)
                .with_context(|| format!("heads[{i}]"))?;
        }
        let names = self.set_names();
        if let Some(name) = names
            .iter()
            .enumerate()
            .find_map(|(i, n)| names[..i].contains(n).then_some(n))
        {
            return Err(ConstraintError::custom(
                OWNER,
                "heads",
                format!("two sets are named {name:?}: the heads' sets' names are distinct"),
            )
            .into());
        }
        Ok(())
    }
}

impl DensePredictionMeta for DensePredictionStructureConfig {
    fn fusion_meta(&self) -> &dyn PyramidFusionMeta {
        &self.fusion
    }

    fn in_channels(&self) -> usize {
        self.backbone.in_channels()
    }

    fn input_multiple(&self) -> [usize; 2] {
        self.backbone.input_multiple()
    }

    fn taps(&self) -> Vec<usize> {
        self.taps.clone()
    }

    fn backbone_maps(&self) -> Vec<(usize, [usize; 2])> {
        self.backbone.feature_maps()
    }

    fn reassemble_meta(&self) -> Option<&dyn PyramidReassembleMeta> {
        self.reassemble
            .as_ref()
            .map(|r| r as &dyn PyramidReassembleMeta)
    }

    fn head_metas(&self) -> Vec<&dyn DenseHeadMeta> {
        self.heads.iter().map(|h| h as &dyn DenseHeadMeta).collect()
    }
}

impl ModuleInit<DensePredictionModel> for DensePredictionStructureConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<DensePredictionModel> {
        self.try_validate()?;
        Ok(DensePredictionModel {
            backbone: self.backbone.try_init(device).context("backbone")?,
            taps: self.taps.clone(),
            reassemble: self
                .reassemble
                .as_ref()
                .map(|r| r.try_init(device))
                .transpose()
                .context("reassemble")?,
            fusion: self.fusion.try_init(device).context("fusion")?,
            heads: self
                .heads
                .iter()
                .enumerate()
                .map(|(i, h)| h.try_init(device).with_context(|| format!("heads[{i}]")))
                .collect::<BunsenResult<_>>()?,
        })
    }
}

/// A dense prediction model: a backbone's feature maps at several strides,
/// an optional [`PyramidReassemble`] of the tapped ones into levels (else
/// they are the levels), a [`PyramidFusion`] over the levels, and heads
/// ([`DenseHead`]) over the fused levels, each its named sets of raw maps.
/// It returns the heads' raw maps; turning them into predictions (boxes,
/// masks) is a decoder's, outside the model.
///
/// Built by [`DensePredictionStructureConfig`].
/// Implements [`DensePredictionMeta`].
///
/// ## Architecture
#[doc = architecture_doc!("dense_prediction_algebra/summary")]
///
/// See [The Dense-Prediction Algebra][mp:dense_prediction_algebra] for the
/// rest: backbones and taps, reassemble, pyramid fusion, heads, named sets of
/// maps, exact strides, and how the YOLO and DPT lines fill the four parts.
///
/// [mp:dense_prediction_algebra]: https://zspacelabs.ai/bunsen/book/modelopedia/dense-algebra.html
#[derive(Module, Debug)]
pub struct DensePredictionModel {
    /// The backbone.
    pub backbone: DenseBackbone,

    /// The backbone feature maps the fusion reads, finest first.
    #[module(skip)]
    pub taps: Vec<usize>,

    /// The reassemble of the tapped maps into the levels; none when `None`.
    pub reassemble: Option<PyramidReassemble>,

    /// The fusion.
    pub fusion: PyramidFusion,

    /// The heads, in order.
    pub heads: Vec<DenseHead>,
}

impl DensePredictionMeta for DensePredictionModel {
    fn fusion_meta(&self) -> &dyn PyramidFusionMeta {
        &self.fusion
    }

    fn in_channels(&self) -> usize {
        self.backbone.in_channels()
    }

    fn input_multiple(&self) -> [usize; 2] {
        self.backbone.input_multiple()
    }

    fn taps(&self) -> Vec<usize> {
        self.taps.clone()
    }

    fn backbone_maps(&self) -> Vec<(usize, [usize; 2])> {
        self.backbone.feature_maps()
    }

    fn reassemble_meta(&self) -> Option<&dyn PyramidReassembleMeta> {
        self.reassemble
            .as_ref()
            .map(|r| r as &dyn PyramidReassembleMeta)
    }

    fn head_metas(&self) -> Vec<&dyn DenseHeadMeta> {
        self.heads.iter().map(|h| h as &dyn DenseHeadMeta).collect()
    }
}

impl InputDTypes for DensePredictionModel {
    /// The backbone's: the dtype its parameters were loaded in.
    fn preferred_dtype(&self) -> FloatDType {
        self.backbone.preferred_dtype()
    }
}

/// Its image entry points cast their images to its dtype, as the backbone's
/// do.
impl CoercesInput for DensePredictionModel {}

impl DensePredictionModel {
    /// The backbone's tapped feature maps, finest first: the reassemble's
    /// input, or the levels when there is none.
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]`, in any float dtype.
    pub fn forward_taps(
        &self,
        images: Tensor<4>,
    ) -> Vec<Tensor<4>> {
        let mut maps: Vec<Option<Tensor<4>>> = self
            .backbone
            .feature_maps_of(images)
            .into_iter()
            .map(Some)
            .collect();
        self.taps
            .iter()
            .map(|&t| maps[t].take().expect("taps are distinct"))
            .collect()
    }

    /// The levels before the fusion, finest first: the tapped maps through
    /// the reassemble, or the tapped maps when there is none. The fusion's
    /// input.
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]`, in any float dtype.
    pub fn forward_reassembled(
        &self,
        images: Tensor<4>,
    ) -> Vec<Tensor<4>> {
        let taps = self.forward_taps(images);
        match &self.reassemble {
            Some(reassemble) => reassemble.forward(taps),
            None => taps,
        }
    }

    /// The fused levels, finest first: the heads' input.
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]`, in any float dtype.
    pub fn forward_levels(
        &self,
        images: Tensor<4>,
    ) -> Vec<Tensor<4>> {
        self.fusion.forward(self.forward_reassembled(images))
    }

    /// The heads' raw maps, each head's sets in turn.
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]`, in any float dtype;
    ///   each side a multiple of the
    ///   [`input_multiple`](DensePredictionMeta::input_multiple), so every
    ///   backbone feature map is a whole fraction of it (a vision encoder
    ///   backbone's own image size, unless its position table resamples). A
    ///   reassemble's downsample rounds an odd side as its steps do, where a
    ///   fusion meets it with a resize to the neighbour's size; every fixed
    ///   resample must meet its neighbour's resolution.
    ///
    /// # Returns
    ///
    /// `[set][map]`: each set's raw maps (a tower set's one per level),
    /// `[batch, out_channels[set][m], height / stride_m, width / stride_m]`
    /// for the set's [`try_set_strides`](DensePredictionMeta::try_set_strides);
    /// a map resized to the input's size is `height x width` exactly.
    pub fn forward(
        &self,
        images: Tensor<4>,
    ) -> Vec<Vec<Tensor<4>>> {
        let [_, _, height, width] = images.dims();
        let levels = self.forward_levels(images);
        self.heads
            .iter()
            .flat_map(|h| h.forward(levels.clone(), [height, width]))
            .collect()
    }

    /// [`forward`](Self::forward), its batch run through the backbone, the
    /// reassemble and the heads `chunk` images at a time, and through the
    /// fusion whole: the same maps, for a smaller peak of memory where the
    /// fusion mixes a clip's frames ([`try_frames`](DensePredictionMeta::try_frames))
    /// and so must see every frame of a clip at once.
    ///
    /// Each image's maps are its own through the backbone, the reassemble
    /// and the heads, so the chunks change no answer; a backend whose
    /// kernels vary with the batch's size may round them otherwise. The
    /// last chunk may be short; a `chunk` of the batch or more is
    /// [`forward`](Self::forward).
    ///
    /// # Arguments
    ///
    /// - `images`: as [`forward`](Self::forward)'s.
    /// - `chunk`: the images per chunk; at least 1.
    ///
    /// # Returns
    ///
    /// As [`forward`](Self::forward): `[set][map]`, each map over the whole
    /// batch.
    ///
    /// # Panics
    ///
    /// When `chunk` is 0, and as [`forward`](Self::forward).
    pub fn forward_chunked(
        &self,
        images: Tensor<4>,
        chunk: usize,
    ) -> Vec<Vec<Tensor<4>>> {
        assert!(chunk > 0, "forward_chunked: a chunk of at least one image");
        let [batch, _, height, width] = images.dims();
        if chunk >= batch {
            return self.forward(images);
        }
        let starts: Vec<usize> = (0..batch).step_by(chunk).collect();
        let span = |start: usize| (start, chunk.min(batch - start));

        let mut parts: Vec<Vec<Tensor<4>>> = Vec::new();
        for &start in &starts {
            let (start, len) = span(start);
            let levels = self.forward_reassembled(images.clone().narrow(0, start, len));
            if parts.is_empty() {
                parts = levels.into_iter().map(|l| vec![l]).collect();
            } else {
                parts.iter_mut().zip(levels).for_each(|(p, l)| p.push(l));
            }
        }
        drop(images);
        let levels = self
            .fusion
            .forward(parts.into_iter().map(|p| Tensor::cat(p, 0)).collect());

        // `[chunk][set][map]`, then each set's maps joined over the chunks.
        let mut sets: Vec<Vec<Vec<Tensor<4>>>> = Vec::new();
        for &start in &starts {
            let (start, len) = span(start);
            let levels: Vec<Tensor<4>> = levels
                .iter()
                .map(|l| l.clone().narrow(0, start, len))
                .collect();
            let maps = self
                .heads
                .iter()
                .flat_map(|h| h.forward(levels.clone(), [height, width]));
            if sets.is_empty() {
                sets = maps
                    .map(|set| set.into_iter().map(|m| vec![m]).collect())
                    .collect();
            } else {
                sets.iter_mut().zip(maps).for_each(|(set, chunk_set)| {
                    set.iter_mut()
                        .zip(chunk_set)
                        .for_each(|(m, part)| m.push(part))
                });
            }
        }
        sets.into_iter()
            .map(|set| set.into_iter().map(|m| Tensor::cat(m, 0)).collect())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use alloc::{
        string::ToString,
        vec,
    };

    use burn::{
        module::Param,
        nn::{
            conv::ConvTranspose2dConfig,
            interpolate::InterpolateMode,
        },
        tensor::{
            DType,
            Distribution,
        },
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            activation::BunsenActivation,
            images::{
                heads::{
                    PyramidCollapseStepConfig,
                    PyramidMapStageConfig,
                    PyramidTowerSetConfig,
                },
                models::{
                    classifier_head::ClassifierHeadConfig,
                    dense_prediction::testing::{
                        dpt_fusion_reference,
                        dpt_head_reference,
                        toy_conv,
                        toy_dense_structure,
                        toy_dpt_dense_structure,
                        toy_dpt_head,
                        toy_reassemble,
                        toy_reassemble_dense_structure,
                        toy_vision_encoder_dense_structure,
                    },
                },
                patching::patch_embed::PatchEmbedConfig,
                pyramid::{
                    PyramidDirection,
                    PyramidMerge,
                    PyramidPassConfig,
                    PyramidResampleConfig,
                    PyramidResizeConfig,
                    PyramidResizeTarget,
                    PyramidStepConfig,
                },
            },
            maps::MapStep2d,
        },
        burner::module::{
            DTypeMapper,
            module_param_shapes,
        },
        errors::testing::ErrorMatcher,
        support::testing::{
            NamedBound,
            REORDER,
            ROUNDING,
            assert_meta,
            assert_tensors_close,
            cpu_device,
            expect_variant,
            guarded_performance_device,
            seeded_tensor,
        },
    };

    /// Whole strides, `[height, width]`, as exact rationals.
    fn whole(stride: [usize; 2]) -> [Ratio<usize>; 2] {
        stride.map(Ratio::from)
    }

    /// A headless conv net: a stem to 4 at stride 2, then three stages of
    /// one strided conv each, to 8, 16 and 32 (strides 4, 8, 16).
    fn backbone(classes: usize) -> ConvNetStructureConfig {
        ConvNetStructureConfig::new(
            toy_conv([3, 4], 3, 2),
            vec![
                toy_conv([4, 8], 3, 2),
                toy_conv([8, 16], 3, 2),
                toy_conv([16, 32], 3, 2),
            ],
            ClassifierHeadConfig::new(32, classes),
        )
    }

    /// A collapse step: a `1x1` conv block over `channels`, then a nearest
    /// upsample by `factor`.
    fn collapse(
        channels: [usize; 2],
        factor: usize,
    ) -> PyramidCollapseStepConfig {
        PyramidCollapseStepConfig::new(
            toy_conv(channels, 1, 1),
            PyramidResampleConfig::nearest(factor),
        )
    }

    /// Taps 1-3 (8, 16, 32 channels), a top-down pass to 12 and 6; two heads:
    /// towers of 5 box and 2 class channels, and a map of 3 `extra` channels
    /// (the coarser levels collapsed, a `3x3` to 4, then a stage: a
    /// transposed conv to twice the finest level's resolution, a `1x1`).
    fn config() -> DensePredictionStructureConfig {
        let up = |[r#in, out]: [usize; 2]| {
            PyramidStepConfig::new(
                PyramidResampleConfig::nearest(2),
                toy_conv([r#in, out], 1, 1),
            )
        };
        let tower = |r#in: usize, out: usize| toy_conv([r#in, out], 3, 1);
        let levels = [6, 12, 32];
        DensePredictionStructureConfig::new(
            DenseBackboneConfig::ConvNet(backbone(0)),
            vec![1, 2, 3],
            PyramidFusionConfig::new(
                vec![8, 16, 32],
                vec![PyramidPassConfig::new(
                    PyramidDirection::TopDown,
                    vec![up([32 + 16, 12]), up([12 + 8, 6])],
                )],
            ),
            vec![
                DenseHeadConfig::Towers(PyramidTowerHeadConfig::new(
                    levels.to_vec(),
                    vec![
                        PyramidTowerSetConfig::new(
                            "boxes".to_string(),
                            levels.iter().map(|&c| tower(c, 5)).collect(),
                        ),
                        PyramidTowerSetConfig::new(
                            "classes".to_string(),
                            levels.iter().map(|&c| tower(c, 2)).collect(),
                        ),
                    ],
                )),
                DenseHeadConfig::Map(
                    PyramidMapHeadConfig::new(
                        "extra".to_string(),
                        levels.to_vec(),
                        vec![collapse([12, 6], 2), collapse([32, 6], 4)],
                    )
                    .with_pre(Some(toy_conv([6, 4], 3, 1)))
                    .with_stages(vec![PyramidMapStageConfig::new(
                        PyramidResampleConfig::Transposed(
                            ConvTranspose2dConfig::new([4, 3], [2, 2]).with_stride([2, 2]),
                        ),
                        toy_conv([3, 3], 1, 1),
                    )]),
                ),
            ],
        )
    }

    #[test]
    fn test_meta() {
        let config = config();
        let model: DensePredictionModel = config.init(&cpu_device());
        let levels = vec![whole([4, 4]), whole([8, 8]), whole([16, 16])];
        assert_meta!([config, model] => {
            in_channels: 3,
            input_multiple: [16, 16],
            taps: vec![1, 2, 3],
            set_names: vec!["boxes", "classes", "extra"],
        });
        for meta in [&config as &dyn DensePredictionMeta, &model] {
            assert_eq!(meta.try_level_strides().unwrap(), levels);
            assert_eq!(
                meta.try_out_channels().unwrap(),
                vec![vec![5, 5, 5], vec![2, 2, 2], vec![3]]
            );
            assert_eq!(
                meta.try_set_strides().unwrap(),
                vec![levels.clone(), levels.clone(), vec![whole([2, 2])]],
                "a tower set's strides are the levels'; a map's the finest's over its upsample"
            );
        }
        for (config, model) in config.heads.iter().zip(&model.heads) {
            assert_meta!([config, model] agree => in_channels, set_names);
            for meta in [config as &dyn DenseHeadMeta, model] {
                assert_eq!(
                    meta.try_out_channels().unwrap(),
                    config.try_out_channels().unwrap()
                );
                assert_eq!(
                    meta.try_set_strides(&levels).unwrap(),
                    config.try_set_strides(&levels).unwrap()
                );
            }
        }
    }

    /// A tap past the backbone's maps, and a collapse step's upsample that
    /// does not meet its level's stride, are errors of the meta, not panics.
    #[test]
    fn test_meta_of_invalid_config() {
        let mut config = config();
        config.taps = vec![1, 2, 9];
        ErrorMatcher::constraint()
            .constraint_on("DensePredictionStructureConfig", "taps[2]")
            .assert_err(&config.try_set_strides());

        let mut config = self::config();
        let DenseHeadConfig::Map(map) = &mut config.heads[1] else {
            panic!("a map head");
        };
        map.collapse[1].resample = PyramidResampleConfig::nearest(2);
        ErrorMatcher::constraint()
            .constraint_on("DenseHead", "collapse[1]")
            .assert_err(&config.try_set_strides());
    }

    /// A map head's stride is the finest level's over its stages' upsamples
    /// exactly: an upsample past the finest stride puts the map at a
    /// fraction of a pixel (x8 on stride 4 is `1/2`).
    #[test]
    fn test_map_stride_below_one() {
        let mut config = config();
        let DenseHeadConfig::Map(map) = &mut config.heads[1] else {
            panic!("a map head");
        };
        map.stages[0].resample = PyramidResampleConfig::Transposed(
            ConvTranspose2dConfig::new([4, 3], [8, 8]).with_stride([8, 8]),
        );
        config.try_validate().unwrap();
        let half = Ratio::new(1, 2);
        assert_eq!(config.try_set_strides().unwrap()[2], vec![[half; 2]]);
        assert_eq!(half.to_string(), "1/2");
    }

    /// A vision encoder of 7x7 patches on 14x14 images (a 2x2 grid), its
    /// levels at stride 7, under a map head upsampled x2: the map is 4x4, at
    /// stride `7/2` (`14 / 4`, reduced), exactly; config and model agree.
    #[test]
    #[serial]
    fn test_fractional_map_stride() {
        let device = cpu_device();
        let mut config = toy_vision_encoder_dense_structure(vec![DenseHeadConfig::Map(
            PyramidMapHeadConfig::new("depth".to_string(), vec![6, 8], vec![])
                .with_pre(Some(toy_conv([6, 4], 1, 1)))
                .with_stages(vec![PyramidMapStageConfig::new(
                    PyramidResampleConfig::Transposed(
                        ConvTranspose2dConfig::new([4, 2], [2, 2]).with_stride([2, 2]),
                    ),
                    toy_conv([2, 2], 1, 1),
                )]),
        )]);
        expect_variant!(
            let DenseBackboneConfig::VisionEncoder(backbone) = &mut config.backbone,
            "a vision encoder backbone",
        );
        backbone.encoder.patch_embed = PatchEmbedConfig::new([14, 14], 7, 3, 8).into();
        backbone.encoder.tokens.n_patches = 4;
        let model: DensePredictionModel = config.init(&device);

        let stride = Ratio::new(14, 4);
        assert_eq!((*stride.numer(), *stride.denom()), (7, 2), "reduced");
        assert_eq!(stride.to_string(), "7/2");
        assert!(Ratio::from(3) < stride && stride < Ratio::from(4));
        assert_meta!([config, model] => {
            input_multiple: [7, 7],
            backbone_maps: vec![(8, [7, 7]); 3],
        });
        for meta in [&config as &dyn DensePredictionMeta, &model] {
            assert_eq!(meta.try_level_strides().unwrap(), vec![whole([7, 7]); 2]);
            assert_eq!(meta.try_set_strides().unwrap(), vec![vec![[stride; 2]]]);
        }

        let images = seeded_tensor::<4>(3, [2, 3, 14, 14], Distribution::Default, &device);
        let out = model.forward(images);
        let [_, channels, h, w] = out[0][0].dims();
        assert_eq!((channels, h, w), (2, 4, 4));
        assert_eq!([stride * h, stride * w], whole([14, 14]));
    }

    /// The input rule is the backbone's: a conv net's coarsest stride (its
    /// last stage map's, tapped or not), a vision encoder's patch stride.
    #[test]
    fn test_input_multiple() {
        let towers = |channels: Vec<usize>| {
            vec![DenseHeadConfig::Towers(PyramidTowerHeadConfig::new(
                channels.clone(),
                vec![PyramidTowerSetConfig::new(
                    "boxes".to_string(),
                    channels.iter().map(|&c| toy_conv([c, 3], 1, 1)).collect(),
                )],
            ))]
        };
        let device = cpu_device();
        let conv = toy_dense_structure(towers(vec![6, 16]));
        let conv_model: DensePredictionModel = conv.init(&device);
        assert_meta!([conv, conv_model] => { input_multiple: [8, 8] });
        assert_eq!(conv_model.backbone.input_multiple(), [8, 8]);

        let mut untapped = config();
        untapped.taps = vec![0, 1, 2];
        assert_eq!(untapped.input_multiple(), [16, 16]);
        assert_eq!(untapped.backbone.input_multiple(), [16, 16]);

        let vit = toy_vision_encoder_dense_structure(towers(vec![6, 8]));
        let vit_model: DensePredictionModel = vit.init(&device);
        assert_meta!([vit, vit_model] => { input_multiple: [4, 4] });
        assert_eq!(vit_model.backbone.input_multiple(), [4, 4]);
    }

    /// The forward is each head over the fusion over the tapped stage maps,
    /// the heads' sets in turn, each raw map at its stride.
    #[test]
    #[serial]
    fn test_forward_composes() {
        let device = cpu_device();
        let model: DensePredictionModel = config().init(&device);
        let images = seeded_tensor::<4>(5, [2, 3, 32, 48], Distribution::Default, &device);

        let DenseBackbone::ConvNet(net) = &model.backbone else {
            panic!("a conv net backbone");
        };
        let maps = net.stage_maps(images.clone());
        let taps: Vec<_> = [1, 2, 3].iter().map(|&t| maps[t].clone()).collect();
        let levels = model.fusion.forward(taps);
        let expected: Vec<_> = model
            .heads
            .iter()
            .flat_map(|h| h.forward(levels.clone(), [32, 48]))
            .collect();
        assert_eq!(expected.len(), 3);

        let out = model.forward(images);
        let strides = model.try_set_strides().unwrap();
        for ((set, expected), strides) in out.into_iter().zip(expected).zip(strides) {
            assert_eq!(set.len(), strides.len());
            for ((map, expected), [sh, sw]) in set.into_iter().zip(expected).zip(strides) {
                let [_, _, h, w] = map.dims();
                assert_eq!(
                    [sh * h, sw * w],
                    whole([32, 48]),
                    "a map's side times its stride"
                );
                assert_tensors_close(&map, &expected, ROUNDING);
            }
        }
    }

    /// Empty, out-of-range or unordered taps; taps the fusion does not take;
    /// no heads, a fusion a head does not take, a map that does not meet the
    /// levels' strides (under a frame naming the head), or two sets of one
    /// name; a backbone with a classifier or pre-pool layers (under a
    /// `backbone` frame) are `Constraint`.
    #[test]
    fn test_illegal() {
        let with = |f: fn(&mut DensePredictionStructureConfig)| {
            let mut config = config();
            f(&mut config);
            config.try_validate()
        };
        ErrorMatcher::constraint()
            .constraint_on("DensePredictionStructureConfig", "taps")
            .assert_err(&with(|c| c.taps.clear()));
        ErrorMatcher::constraint()
            .constraint_on("DensePredictionStructureConfig", "taps[2]")
            .assert_err(&with(|c| c.taps = vec![1, 2, 4]));
        ErrorMatcher::constraint()
            .constraint_on("DensePredictionStructureConfig", "taps")
            .assert_err(&with(|c| c.taps = vec![2, 1, 3]));
        ErrorMatcher::constraint()
            .constraint_on("DensePredictionStructureConfig", "fusion.in_channels")
            .assert_err(&with(|c| c.taps = vec![0, 2, 3]));
        ErrorMatcher::constraint()
            .constraint_on("DensePredictionStructureConfig", "heads[0].in_channels")
            .assert_err(&with(|c| {
                c.fusion.passes[0].steps[1].fuse = toy_conv([12 + 8, 7], 1, 1);
            }));
        ErrorMatcher::constraint()
            .constraint_on("DensePredictionStructureConfig", "heads")
            .assert_err(&with(|c| c.heads.clear()));
        ErrorMatcher::constraint()
            .constraint_on("DenseHead", "collapse[0]")
            .frame_contains("heads[1]")
            .assert_err(&with(|c| {
                let DenseHeadConfig::Map(map) = &mut c.heads[1] else {
                    panic!("a map head");
                };
                map.collapse[0].resample = PyramidResampleConfig::nearest(4);
            }));
        ErrorMatcher::constraint()
            .constraint_on("DensePredictionStructureConfig", "heads")
            .message_contains("\"boxes\"")
            .assert_err(&with(|c| {
                let first = c.heads[0].clone();
                c.heads.push(first);
            }));
        ErrorMatcher::constraint()
            .constraint_on("ConvNetStructureConfig", "head")
            .frame_contains("backbone")
            .assert_err(&with(|c| {
                c.backbone = DenseBackboneConfig::ConvNet(backbone(10))
            }));
        ErrorMatcher::constraint()
            .constraint_on("ConvNetStructureConfig", "pre_pool")
            .frame_contains("backbone")
            .assert_err(&with(|c| {
                c.backbone = DenseBackboneConfig::ConvNet(
                    backbone(0).with_pre_pool(Some(toy_conv([32, 32], 1, 1))),
                );
            }));
    }

    /// [`config`] with its map head behind a fusion of its own (`1x1`
    /// laterals to 5; a top-down pass that upsamples by nearest x2, adds,
    /// and refines by a `3x3`), its collapse and `pre` on the fusion's 5
    /// channels.
    fn fused_config() -> DensePredictionStructureConfig {
        let mut config = config();
        let step = || {
            PyramidStepConfig::new(PyramidResampleConfig::nearest(2), toy_conv([5, 5], 3, 1))
                .with_merge(PyramidMerge::Add)
        };
        let fusion = PyramidFusionConfig::new(
            vec![6, 12, 32],
            vec![PyramidPassConfig::new(
                PyramidDirection::TopDown,
                vec![step(), step()],
            )],
        )
        .with_laterals(vec![
            toy_conv([6, 5], 1, 1),
            toy_conv([12, 5], 1, 1),
            toy_conv([32, 5], 1, 1),
        ]);
        let DenseHeadConfig::Map(mut map) = config.heads.pop().unwrap() else {
            panic!("a map head");
        };
        map.in_channels = vec![5, 5, 5];
        map.collapse = vec![collapse([5, 5], 2), collapse([5, 5], 4)];
        map.pre = Some(toy_conv([5, 4], 3, 1));
        config
            .heads
            .push(DenseHeadConfig::Fused(FusedDenseHeadConfig::new(
                fusion,
                vec![DenseHeadConfig::Map(map)],
            )));
        config
    }

    /// A fused head reads the model's levels, and returns its heads' sets
    /// at their strides over the same levels.
    #[test]
    fn test_fused_meta() {
        let config = fused_config();
        let model: DensePredictionModel = config.init(&cpu_device());
        let levels = vec![whole([4, 4]), whole([8, 8]), whole([16, 16])];
        assert_meta!([config, model] => {
            set_names: vec!["boxes", "classes", "extra"],
        });
        for meta in [&config as &dyn DensePredictionMeta, &model] {
            assert_eq!(
                meta.try_out_channels().unwrap(),
                vec![vec![5, 5, 5], vec![2, 2, 2], vec![3]]
            );
            assert_eq!(
                meta.try_set_strides().unwrap(),
                vec![levels.clone(), levels.clone(), vec![whole([2, 2])]]
            );
        }
        let fused = config.heads[1].as_fused().expect("a fused head");
        let DenseHead::Fused(module) = &model.heads[1] else {
            panic!("a fused head");
        };
        for meta in [fused as &dyn FusedDenseHeadMeta, module] {
            assert_eq!(meta.fusion_meta().in_channels(), vec![6, 12, 32]);
            assert_eq!(
                meta.fusion_meta().try_out_channels().unwrap(),
                vec![5, 5, 5]
            );
            let names: Vec<_> = meta
                .head_metas()
                .into_iter()
                .flat_map(|h| h.set_names())
                .collect();
            assert_eq!(names, vec!["extra"]);
        }
        let (head_config, head) = (&config.heads[1], &model.heads[1]);
        assert_meta!([head_config, head] agree => in_channels, set_names);
        assert_eq!(head_config.in_channels(), vec![6, 12, 32]);
    }

    /// A fused head's sets are its heads' over its fusion's levels.
    #[test]
    #[serial]
    fn test_fused_forward_composes() {
        let device = cpu_device();
        let model: DensePredictionModel = fused_config().init(&device);
        let images = seeded_tensor::<4>(5, [2, 3, 32, 48], Distribution::Default, &device);
        let levels = model.forward_levels(images.clone());
        let DenseHead::Fused(fused) = &model.heads[1] else {
            panic!("a fused head");
        };
        let fused_levels = fused.fusion.forward(levels);
        let DenseHead::Map(map) = &fused.heads[0] else {
            panic!("a map head");
        };
        let expected = map.forward(fused_levels, [32, 48]);
        let out = model.forward(images);
        assert_eq!(out.len(), 3);
        assert_eq!(out[2].len(), 1);
        assert_eq!(out[2][0].dims(), [2, 3, 16, 24]);
        assert_tensors_close(&out[2][0], &expected, ROUNDING);
    }

    /// A fused head with no heads, whose fusion does not take the model's
    /// levels, or whose head does not take its fusion's, is `Constraint`.
    #[test]
    fn test_fused_illegal() {
        let with = |f: fn(&mut FusedDenseHeadConfig)| {
            let mut config = fused_config();
            let DenseHeadConfig::Fused(fused) = &mut config.heads[1] else {
                panic!("a fused head");
            };
            f(fused);
            config.try_validate()
        };
        ErrorMatcher::constraint()
            .constraint_on("FusedDenseHeadConfig", "heads")
            .frame_contains("heads[1]")
            .assert_err(&with(|f| f.heads.clear()));
        ErrorMatcher::constraint()
            .constraint_on("DensePredictionStructureConfig", "heads[1].in_channels")
            .assert_err(&with(|f| {
                f.fusion.in_channels = vec![6, 12, 33];
                f.fusion.laterals[2] = toy_conv([33, 5], 1, 1);
            }));
        ErrorMatcher::constraint()
            .constraint_on("FusedDenseHeadConfig", "heads[0].in_channels")
            .assert_err(&with(|f| {
                let DenseHeadConfig::Map(map) = &mut f.heads[0] else {
                    panic!("a map head");
                };
                map.in_channels = vec![6, 12, 32];
                map.collapse = vec![collapse([12, 6], 2), collapse([32, 6], 4)];
                map.pre = Some(toy_conv([6, 4], 3, 1));
            }));
    }

    /// [`toy_reassemble_dense_structure`] under towers of 3 channels over its
    /// levels (6, 6, 6 and 7 channels).
    fn reassemble_config() -> DensePredictionStructureConfig {
        let levels = [6, 6, 6, 7];
        toy_reassemble_dense_structure(vec![DenseHeadConfig::Towers(PyramidTowerHeadConfig::new(
            levels.to_vec(),
            vec![PyramidTowerSetConfig::new(
                "boxes".to_string(),
                levels.iter().map(|&c| toy_conv([c, 3], 1, 1)).collect(),
            )],
        ))])
    }

    /// A vision encoder's four taps at stride 14, reassembled: the levels
    /// are at strides `7/2`, 7, 14 and 28, exactly; config and model agree.
    /// Without a reassemble the taps are the levels.
    #[test]
    fn test_reassemble_meta() {
        let config = reassemble_config();
        let model: DensePredictionModel = config.init(&cpu_device());
        let levels = vec![
            [Ratio::new(7, 2); 2],
            whole([7, 7]),
            whole([14, 14]),
            whole([28, 28]),
        ];
        assert_meta!([config, model] => {
            input_multiple: [14, 14],
            taps: vec![0, 1, 2, 3],
            backbone_maps: vec![(8, [14, 14]); 4],
        });
        for meta in [&config as &dyn DensePredictionMeta, &model] {
            assert_eq!(meta.try_level_strides().unwrap(), levels);
            assert_eq!(meta.try_set_strides().unwrap(), vec![levels.clone()]);
            let reassemble = meta.reassemble_meta().expect("a reassemble");
            assert_eq!(reassemble.in_channels(), vec![8; 4]);
            assert_eq!(reassemble.try_out_channels().unwrap(), vec![4, 5, 6, 7]);
        }
        let plain = self::config();
        assert!(plain.reassemble_meta().is_none());
        let plain_model: DensePredictionModel = plain.init(&cpu_device());
        assert!(plain_model.reassemble_meta().is_none());
    }

    /// The levels are the reassemble over the taps (3x3 maps of 42x42
    /// images) at 12x12, 6x6, 3x3 and 2x2: each side times its level's
    /// stride is the input's, but the coarsest's, where the stride-2 conv
    /// rounds the odd 3 up to 2 (stride 28 nominal); the fusion and the
    /// heads run over them.
    #[test]
    #[serial]
    fn test_reassemble_forward_composes() {
        let device = cpu_device();
        let model: DensePredictionModel = reassemble_config().init(&device);
        let images = seeded_tensor::<4>(5, [2, 3, 42, 42], Distribution::Default, &device);

        let taps = model.forward_taps(images.clone());
        let tap_dims: Vec<_> = taps.iter().map(|t| t.dims()).collect();
        assert_eq!(tap_dims, vec![[2, 8, 3, 3]; 4]);
        let expected = model
            .reassemble
            .as_ref()
            .expect("a reassemble")
            .forward(taps);
        let reassembled = model.forward_reassembled(images.clone());
        let dims: Vec<_> = reassembled.iter().map(|t| t.dims()).collect();
        assert_eq!(
            dims,
            vec![[2, 4, 12, 12], [2, 5, 6, 6], [2, 6, 3, 3], [2, 7, 2, 2]]
        );
        let strides = model.try_level_strides().unwrap();
        for ((level, expected), [sh, sw]) in reassembled.iter().zip(&expected).zip(&strides[..3]) {
            let [_, _, h, w] = level.dims();
            assert_eq!([*sh * h, *sw * w], whole([42, 42]));
            assert_tensors_close(level, expected, ROUNDING);
        }
        assert_eq!((3usize.div_ceil(2), strides[3]), (2, whole([28, 28])));
        assert_tensors_close(&reassembled[3], &expected[3], ROUNDING);

        let levels = model.fusion.forward(reassembled);
        for (level, fused) in levels.iter().zip(model.forward_levels(images.clone())) {
            assert_tensors_close(&fused, level, ROUNDING);
        }
        let out = model.forward(images);
        let expected = model.heads[0].forward(levels, [42, 42]);
        assert_eq!(out.len(), 1);
        for (map, expected) in out[0].iter().zip(&expected[0]) {
            assert_tensors_close(map, expected, ROUNDING);
        }
        let out_dims: Vec<_> = out[0].iter().map(|t| t.dims()).collect();
        assert_eq!(
            out_dims,
            vec![[2, 3, 12, 12], [2, 3, 6, 6], [2, 3, 3, 3], [2, 3, 2, 2]]
        );
    }

    /// The reassemble's parameters sit under `reassemble.levels.{i}`: the
    /// projection's conv at `project.steps.0.conv`, a transposed conv at
    /// `resample`, a strided conv at `resample.steps.0.conv`; a model
    /// without one has none.
    #[test]
    fn test_reassemble_param_paths() {
        let model: DensePredictionModel = reassemble_config().init(&cpu_device());
        let mut paths: Vec<_> = module_param_shapes(&model)
            .into_iter()
            .map(|p| p.path)
            .filter(|p| p.starts_with("reassemble."))
            .collect();
        paths.sort();
        let mut expected = Vec::new();
        for i in 0..4 {
            for param in ["weight", "bias"] {
                expected.push(format!(
                    "reassemble.levels.{i}.project.steps.0.conv.{param}"
                ));
                match i {
                    0 | 1 => expected.push(format!("reassemble.levels.{i}.resample.{param}")),
                    3 => expected.push(format!(
                        "reassemble.levels.{i}.resample.steps.0.conv.{param}"
                    )),
                    _ => {}
                }
            }
        }
        expected.sort();
        assert_eq!(paths, expected);

        let plain: DensePredictionModel = config().init(&cpu_device());
        assert!(
            module_param_shapes(&plain)
                .iter()
                .all(|p| !p.path.starts_with("reassemble"))
        );
    }

    /// [`toy_dpt_dense_structure`] under towers of 3 channels over its four
    /// levels of 6 channels.
    fn dpt_config() -> DensePredictionStructureConfig {
        toy_dpt_dense_structure(vec![DenseHeadConfig::Towers(PyramidTowerHeadConfig::new(
            vec![6; 4],
            vec![PyramidTowerSetConfig::new(
                "boxes".to_string(),
                (0..4).map(|_| toy_conv([6, 3], 1, 1)).collect(),
            )],
        ))])
    }

    /// DPT's fusion over the reassembled levels keeps their resolutions
    /// (12x12, 6x6, 3x3 and 2x2 on 42x42 images) and strides, at 6
    /// channels each.
    #[test]
    #[serial]
    fn test_dpt_fusion_levels() {
        let config = dpt_config();
        config.try_validate().unwrap();
        assert_eq!(
            config.try_level_strides().unwrap(),
            reassemble_config().try_level_strides().unwrap()
        );
        let device = cpu_device();
        let model: DensePredictionModel = config.init(&device);
        let images = seeded_tensor::<4>(5, [2, 3, 42, 42], Distribution::Default, &device);
        let dims: Vec<_> = model
            .forward_levels(images)
            .iter()
            .map(|t| t.dims())
            .collect();
        assert_eq!(
            dims,
            vec![[2, 6, 12, 12], [2, 6, 6, 6], [2, 6, 3, 3], [2, 6, 2, 2]]
        );
    }

    /// DPT's fusion's parameters: each level's lateral at
    /// `fusion.laterals.{i}.steps`, its bias-free projection at `0.conv`,
    /// its residual conv unit's convs at `1.path.steps.{0,1}.conv`, and the
    /// coarsest's out-conv at `2.conv`; each step's at
    /// `fusion.passes.0.steps.{k}.fuse.steps`, its residual conv unit at
    /// `0.path.steps.{0,1}.conv` and its out-conv at `1.conv`. Step `k`
    /// updates level `2 - k`.
    #[test]
    fn test_dpt_fusion_param_paths() {
        let model: DensePredictionModel = dpt_config().init(&cpu_device());
        let mut paths: Vec<_> = module_param_shapes(&model)
            .into_iter()
            .map(|p| p.path)
            .filter(|p| p.starts_with("fusion."))
            .collect();
        paths.sort();
        let unit = |prefix: &str| {
            [0, 1]
                .into_iter()
                .flat_map(|j| {
                    ["weight", "bias"].map(|p| format!("{prefix}.path.steps.{j}.conv.{p}"))
                })
                .collect::<Vec<_>>()
        };
        let mut expected = Vec::new();
        for i in 0..4 {
            let lateral = format!("fusion.laterals.{i}.steps");
            expected.push(format!("{lateral}.0.conv.weight"));
            expected.extend(unit(&format!("{lateral}.1")));
        }
        for p in ["weight", "bias"] {
            expected.push(format!("fusion.laterals.3.steps.2.conv.{p}"));
        }
        for k in 0..3 {
            let fuse = format!("fusion.passes.0.steps.{k}.fuse.steps");
            expected.extend(unit(&format!("{fuse}.0")));
            for p in ["weight", "bias"] {
                expected.push(format!("{fuse}.1.conv.{p}"));
            }
        }
        expected.sort();
        assert_eq!(paths, expected);
    }

    /// [`toy_dpt_dense_structure`] under DPT's depth head: a [`toy_dpt_head`]
    /// over its four levels of 6 channels, to 3 then 4 hidden channels, to 1.
    fn dpt_head_config() -> DensePredictionStructureConfig {
        toy_dpt_dense_structure(vec![DenseHeadConfig::Map(toy_dpt_head(4, 6, 4))])
    }

    /// DPT's depth map is one channel at the input's stride, 1, exactly; the
    /// head's stages: the x2 to stride `7/4`, then the resize to the input's
    /// size. Config and model agree.
    #[test]
    fn test_dpt_head_meta() {
        let config = dpt_head_config();
        config.try_validate().unwrap();
        let model: DensePredictionModel = config.init(&cpu_device());
        for meta in [&config as &dyn DensePredictionMeta, &model] {
            assert_eq!(meta.set_names(), vec!["depth"]);
            assert_eq!(meta.try_out_channels().unwrap(), vec![vec![1]]);
            assert_eq!(meta.try_set_strides().unwrap(), vec![vec![whole([1, 1])]]);
        }
        let head = config.heads[0].as_map().expect("a map head");
        let mut doubled = head.clone();
        doubled.stages.pop();
        assert_eq!(
            doubled.try_map_stride([Ratio::new(7, 2); 2]).unwrap(),
            [Ratio::new(7, 4); 2]
        );
    }

    /// The toy DPT model on `images`, in transformers' order from the
    /// reassembled levels on: [`dpt_fusion_reference`] (each fusion layer's
    /// out-conv after its interpolation), then [`dpt_head_reference`] over
    /// its finest result, to the images' size.
    fn dpt_transformers_order(
        model: &DensePredictionModel,
        images: Tensor<4>,
    ) -> Tensor<4> {
        let [_, _, height, width] = images.dims();
        let paths = dpt_fusion_reference(&model.fusion, model.forward_reassembled(images));
        let DenseHead::Map(head) = &model.heads[0] else {
            panic!("a map head");
        };
        dpt_head_reference(head, paths[0].clone(), [height, width])
    }

    /// The toy DPT depth model, seeded, its last conv (`conv3`) made
    /// non-negative so that the final `ReLU` passes every pixel (its input,
    /// `conv2`'s `ReLU`, is non-negative too): a positive map, every value
    /// compared.
    fn dpt_head_model(device: &Device) -> DensePredictionModel {
        device.seed(29);
        let mut model: DensePredictionModel = dpt_head_config().init(device);
        let DenseHead::Map(head) = &mut model.heads[0] else {
            panic!("a map head");
        };
        expect_variant!(
            let MapStep2d::Conv(conv3) = &mut head.stages[1].refine.steps[1],
            "conv3",
        );
        assert!(
            matches!(conv3.act, Some(BunsenActivation::Relu(_))),
            "conv3's ReLU"
        );
        conv3.conv.weight = Param::from_tensor(conv3.conv.weight.val().abs());
        conv3.conv.bias = conv3
            .conv
            .bias
            .take()
            .map(|b| Param::from_tensor(b.val().abs()));
        model
    }

    /// The toy DPT depth model end to end (backbone, reassemble, fusion,
    /// head) is transformers' order computed directly, up to the fusion's
    /// out-conv order, on unit-normal 42x42 images: a 42x42 map, the
    /// input's size, positive throughout. A max abs diff of `6.0e-8` in
    /// f32 (measured on wgpu), held to [`REORDER`]; `1.1e-16` in f64 on
    /// the CPU, held to `1e-12`.
    #[test]
    #[serial]
    fn test_dpt_head_is_transformers_up_to_order() {
        let (device, _memory) = guarded_performance_device();
        let model = dpt_head_model(&device);
        let images = seeded_tensor::<4>(7, [2, 3, 42, 42], Distribution::Normal(0.0, 1.0), &device);
        let out = model.forward(images.clone());
        assert_eq!((out.len(), out[0].len()), (1, 1));
        let map = out[0][0].clone();
        assert_eq!(map.dims(), [2, 1, 42, 42]);
        let lowest: f64 = map.clone().min().into_scalar();
        assert!(lowest > 0.0, "a positive map: {lowest:e}");
        let expected = dpt_transformers_order(&model, images.clone());
        assert_eq!(expected.dims(), [2, 1, 42, 42]);
        assert_tensors_close(&map, &expected, REORDER);

        let cpu = cpu_device();
        if !cpu.supports_dtype(DType::F64) {
            return;
        }
        let model = model.fork(&cpu).map(&mut DTypeMapper::new(DType::F64));
        let images = images.to_device(&cpu).cast(DType::F64);
        let map = model.forward(images.clone()).remove(0).remove(0);
        assert_eq!((map.dtype(), map.dims()), (DType::F64, [2, 1, 42, 42]));
        let expected = dpt_transformers_order(&model, images);
        let worst: f64 = (map - expected).abs().max().into_scalar();
        NamedBound::new("DPT's f64 reorder", 1e-12).assert_holds(
            "the toy DPT depth map against transformers' order",
            worst,
            &cpu,
        );
    }

    /// The toy DPT depth model on non-square 42x56 images, a 3x4 patch grid
    /// against its 3x3 table, by each resample rule: its backbone's maps are
    /// those of a twin built at 42x56 whose fixed table is the resampled
    /// one, and the depth map (42x56, positive) is transformers' order
    /// computed directly from the reassembled levels. A max abs diff of
    /// `6.0e-8` in f32 (measured on wgpu), held to [`REORDER`]; `1.1e-16` in
    /// f64 on the CPU, held to `1e-12`; the same by either rule.
    #[test]
    #[serial]
    fn test_dpt_runs_non_square_inputs() {
        use crate::blocks::{
            images::patching::pos_embed_resample::PosEmbedResample,
            transformers::models::vision_encoder::VisionPatchEmbed,
        };

        let (device, _memory) = guarded_performance_device();
        let cpu = cpu_device();
        for rule in [
            PosEmbedResample::ToSize,
            PosEmbedResample::ScaleOffset { offset: 0.1 },
        ] {
            let mut model = dpt_head_model(&device);
            expect_variant!(
                let DenseBackbone::VisionEncoder(backbone) = &mut model.backbone,
                "a vision encoder backbone",
            );
            backbone.encoder.tokens.pos_resample = rule;
            let images =
                seeded_tensor::<4>(8, [2, 3, 42, 56], Distribution::Normal(0.0, 1.0), &device);

            let mut twin = backbone.clone();
            let encoder = &mut twin.encoder;
            expect_variant!(
                let VisionPatchEmbed::Patches(patches) = &mut encoder.patch_embed,
                "a patch conv",
            );
            patches.input_resolution = [42, 56];
            encoder.tokens.pos_embed = backbone
                .encoder
                .tokens
                .pos_embed_at([3, 3], [3, 4])
                .map(Param::from_tensor);
            encoder.tokens.n_patches = 12;
            encoder.tokens.pos_resample = PosEmbedResample::Fixed;
            let maps = backbone.feature_maps_of(images.clone());
            assert_eq!(maps[3].dims(), [2, 8, 3, 4]);
            for (map, expected) in maps.iter().zip(twin.feature_maps_of(images.clone())) {
                assert_tensors_close(map, &expected, ROUNDING);
            }

            let map = model.forward(images.clone()).remove(0).remove(0);
            assert_eq!(map.dims(), [2, 1, 42, 56]);
            let lowest: f64 = map.clone().min().into_scalar();
            assert!(lowest > 0.0, "{rule:?}: a positive map: {lowest:e}");
            let expected = dpt_transformers_order(&model, images.clone());
            assert_tensors_close(&map, &expected, REORDER);

            if !cpu.supports_dtype(DType::F64) {
                continue;
            }
            let model = model.fork(&cpu).map(&mut DTypeMapper::new(DType::F64));
            let images = images.to_device(&cpu).cast(DType::F64);
            let map = model.forward(images.clone()).remove(0).remove(0);
            assert_eq!((map.dtype(), map.dims()), (DType::F64, [2, 1, 42, 56]));
            let expected = dpt_transformers_order(&model, images);
            let worst: f64 = (map - expected).abs().max().into_scalar();
            NamedBound::new("DPT's f64 reorder", 1e-12).assert_holds(
                "the toy DPT depth map on a non-square input against transformers' order",
                worst,
                &cpu,
            );
        }
    }

    /// DPT's head's parameters, for a checkpoint's rekey: `conv1` (upstream's
    /// `scratch.output_conv1`) at `heads.0.stages.0.refine.steps.0.conv`;
    /// `conv2` and `conv3` (upstream's `scratch.output_conv2.0` and `.2`) at
    /// `heads.0.stages.1.refine.steps.{0,1}.conv`; the two resamples have
    /// none.
    #[test]
    fn test_dpt_head_param_paths() {
        let model: DensePredictionModel = dpt_head_config().init(&cpu_device());
        let mut paths: Vec<_> = module_param_shapes(&model)
            .into_iter()
            .map(|p| p.path)
            .filter(|p| p.starts_with("heads."))
            .collect();
        paths.sort();
        let mut expected: Vec<_> = [(0, 0), (1, 0), (1, 1)]
            .into_iter()
            .flat_map(|(stage, step)| {
                ["weight", "bias"]
                    .map(|p| format!("heads.0.stages.{stage}.refine.steps.{step}.conv.{p}"))
            })
            .collect();
        expected.sort();
        assert_eq!(paths, expected);
    }

    /// A reassemble that does not take the tapped maps' channels, a fusion
    /// that does not take its levels', its own errors (under a `reassemble`
    /// frame), and a reassemble of other than one level per tap are
    /// `Constraint`.
    #[test]
    fn test_reassemble_illegal() {
        let with = |f: fn(&mut DensePredictionStructureConfig)| {
            let mut config = reassemble_config();
            f(&mut config);
            config
        };
        ErrorMatcher::constraint()
            .constraint_on("DensePredictionStructureConfig", "reassemble.in_channels")
            .assert_err(&with(|c| c.reassemble = Some(toy_reassemble(9))).try_validate());
        ErrorMatcher::constraint()
            .constraint_on("DensePredictionStructureConfig", "fusion.in_channels")
            .message_contains("reassembled")
            .assert_err(&with(|c| c.fusion.in_channels[0] = 5).try_validate());
        ErrorMatcher::constraint()
            .constraint_on("PyramidReassembleConfig", "levels")
            .frame_contains("reassemble")
            .assert_err(
                &with(|c| {
                    c.reassemble.as_mut().unwrap().levels.pop();
                })
                .try_validate(),
            );
        let resized = with(|c| {
            c.reassemble.as_mut().unwrap().levels[1].resample =
                Some(PyramidResampleConfig::Resize(PyramidResizeConfig::new(
                    PyramidResizeTarget::Neighbour,
                    InterpolateMode::Linear {
                        coordinate_transform:
                            burn::tensor::ops::CoordinateTransformMode::AlignCorners,
                    },
                )));
        });
        for result in [
            resized.try_validate(),
            resized.try_level_strides().map(|_| ()),
        ] {
            ErrorMatcher::constraint()
                .constraint_on("PyramidReassembleConfig", "levels[1].resample")
                .frame_contains("reassemble")
                .assert_err(&result);
        }
        let short = with(|c| {
            let reassemble = c.reassemble.as_mut().unwrap();
            reassemble.levels.pop();
            reassemble.in_channels.pop();
        });
        ErrorMatcher::constraint()
            .constraint_on("DensePredictionStructureConfig", "reassemble.levels")
            .assert_err(&short.try_level_strides());
        ErrorMatcher::constraint()
            .constraint_on("DensePredictionStructureConfig", "reassemble.in_channels")
            .assert_err(&short.try_validate());
    }
}
