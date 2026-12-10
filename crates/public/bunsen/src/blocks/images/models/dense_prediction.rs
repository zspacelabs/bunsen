//! `DensePredictionModel`: a backbone, a pyramid fusion and heads.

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

use crate::{
    blocks::{
        images::{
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
            },
        },
        maps::MapSeq2dMeta,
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
/// predicts on.
///
/// Implemented by [`DensePredictionConfig`] and [`DensePredictionModel`].
pub trait DensePredictionMeta {
    /// The image channels the backbone takes.
    fn in_channels(&self) -> usize;

    /// The backbone feature maps the fusion reads, finest first: indices
    /// into its feature maps (a conv net's
    /// [`stage_maps`](ConvNetModel::stage_maps): 0 the stem, `i + 1` stage
    /// `i`).
    fn taps(&self) -> Vec<usize>;

    /// Each level's stride: the backbone's total stride at its tap,
    /// `[height, width]`, finest first.
    fn level_strides(&self) -> Vec<[usize; 2]>;

    /// The heads' sets' names, in order: each head's, in the heads' order.
    fn set_names(&self) -> Vec<&str>;

    /// Each set's output channels per map: `[set][map]`.
    fn out_channels(&self) -> Vec<Vec<usize>>;

    /// Each set's maps' strides, `[height, width]`: `[set][map]`. A tower
    /// set's are the levels'; a map head's one map's is the finest level's
    /// over its upsample factor.
    fn set_strides(&self) -> Vec<Vec<[usize; 2]>>;
}

/// A map head's one stride: the finest level's over its upsample `factor`,
/// when that divides it exactly.
fn map_stride(
    finest: [usize; 2],
    factor: [usize; 2],
) -> Option<[usize; 2]> {
    let div = |s: usize, f: usize| (f > 0 && s.is_multiple_of(f)).then(|| s / f);
    Some([div(finest[0], factor[0])?, div(finest[1], factor[1])?])
}

/// [`DenseHead`] Config: one head over the fused levels.
// A few per model: the variants' size gap costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
#[derive(Config, Debug)]
pub enum DenseHeadConfig {
    /// Per-level towers, in named sets.
    Towers(PyramidTowerHeadConfig),

    /// One map, from the levels merged into the finest.
    Map(PyramidMapHeadConfig),
}

impl DenseHeadConfig {
    /// The head's towers, when it is a tower head.
    pub fn as_towers(&self) -> Option<&PyramidTowerHeadConfig> {
        match self {
            Self::Towers(c) => Some(c),
            Self::Map(_) => None,
        }
    }

    /// The head's map, when it is a map head.
    pub fn as_map(&self) -> Option<&PyramidMapHeadConfig> {
        match self {
            Self::Map(c) => Some(c),
            Self::Towers(_) => None,
        }
    }

    /// The level channels the head reads, finest first.
    fn in_channels(&self) -> Vec<usize> {
        match self {
            Self::Towers(c) => PyramidTowerHeadMeta::in_channels(c),
            Self::Map(c) => PyramidMapHeadMeta::in_channels(c),
        }
    }

    /// Its sets' names, in order.
    fn set_names(&self) -> Vec<&str> {
        match self {
            Self::Towers(c) => c.set_names(),
            Self::Map(c) => vec![c.name()],
        }
    }

    /// Its sets' channels per map.
    fn out_channels(&self) -> Vec<Vec<usize>> {
        match self {
            Self::Towers(c) => PyramidTowerHeadMeta::out_channels(c),
            Self::Map(c) => vec![vec![PyramidMapHeadMeta::out_channels(c)]],
        }
    }

    /// Its sets' strides per map, given the levels' `strides`; `None` when a
    /// map head's upsample does not divide the finest level's stride.
    fn set_strides(
        &self,
        strides: &[[usize; 2]],
    ) -> Option<Vec<Vec<[usize; 2]>>> {
        Some(match self {
            Self::Towers(c) => c.set_names().iter().map(|_| strides.to_vec()).collect(),
            Self::Map(c) => vec![vec![map_stride(strides[0], c.upsample_factor())?]],
        })
    }

    /// Checks it is valid.
    fn try_validate(&self) -> BunsenResult<()> {
        match self {
            Self::Towers(c) => c.try_validate(),
            Self::Map(c) => c.try_validate(),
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
        })
    }
}

/// One head of a [`DensePredictionModel`]: what it predicts from the fused
/// levels, as named sets of raw maps.
// A few per model: the variants' size gap costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
#[derive(Module, Debug)]
pub enum DenseHead {
    /// Per-level towers, in named sets.
    Towers(PyramidTowerHead),

    /// One map, from the levels merged into the finest.
    Map(PyramidMapHead),
}

impl DenseHead {
    /// Its sets' names, in order.
    pub fn set_names(&self) -> Vec<&str> {
        match self {
            Self::Towers(h) => h.set_names(),
            Self::Map(h) => vec![h.name()],
        }
    }

    /// Its sets' channels per map.
    pub fn out_channels(&self) -> Vec<Vec<usize>> {
        match self {
            Self::Towers(h) => PyramidTowerHeadMeta::out_channels(h),
            Self::Map(h) => vec![vec![PyramidMapHeadMeta::out_channels(h)]],
        }
    }

    /// Its sets' strides per map, given the levels' `strides`.
    ///
    /// # Panics
    ///
    /// When a map head's upsample does not divide the finest level's stride,
    /// which building it from a validated config rules out.
    pub fn set_strides(
        &self,
        strides: &[[usize; 2]],
    ) -> Vec<Vec<[usize; 2]>> {
        match self {
            Self::Towers(h) => h.set_names().iter().map(|_| strides.to_vec()).collect(),
            Self::Map(h) => vec![vec![
                map_stride(strides[0], h.upsample_factor())
                    .expect("the upsample divides the finest stride"),
            ]],
        }
    }

    /// Its raw maps over the fused `levels`, finest first: `[set][map]`.
    pub fn forward(
        &self,
        levels: Vec<Tensor<4>>,
    ) -> Vec<Vec<Tensor<4>>> {
        match self {
            Self::Towers(h) => h.forward(levels),
            Self::Map(h) => vec![vec![h.forward(levels)]],
        }
    }
}

/// [`DenseBackbone`] Config.
#[derive(Config, Debug)]
pub enum DenseBackboneConfig {
    /// A conv net, headless: its stem and stages.
    ConvNet(ConvNetStructureConfig),
}

impl DenseBackboneConfig {
    /// Each feature map's channels and total stride, as `stage_maps` returns
    /// them.
    fn feature_maps(&self) -> Vec<(usize, [usize; 2])> {
        match self {
            Self::ConvNet(c) => conv_net_feature_maps(&c.stem, c.stem_pool.as_ref(), &c.stages),
        }
    }

    /// The image channels.
    fn in_channels(&self) -> usize {
        match self {
            Self::ConvNet(c) => ConvNetMeta::in_channels(c),
        }
    }

    /// Checks it is valid and only what a dense backbone runs: no pre-pool
    /// layers and no classifier.
    fn try_validate(&self) -> BunsenResult<()> {
        match self {
            Self::ConvNet(c) => {
                c.try_validate()?;
                if c.pre_pool.is_some() {
                    return Err(ConstraintError::custom(
                        "DensePredictionConfig",
                        "backbone.pre_pool",
                        "a dense backbone ends at its last stage: no pre-pool layers",
                    )
                    .into());
                }
                if c.num_classes() != 0 {
                    return Err(ConstraintError::custom(
                        "DensePredictionConfig",
                        "backbone.head",
                        format!(
                            "a dense backbone is headless (num_classes 0), not {}",
                            c.num_classes()
                        ),
                    )
                    .into());
                }
                Ok(())
            }
        }
    }
}

/// A conv net's feature maps' channels and total strides: the stem's convs,
/// then each stage's output.
fn conv_net_feature_maps<S: MapSeq2dMeta>(
    stem: &S,
    stem_pool: Option<&S>,
    stages: &[S],
) -> Vec<(usize, [usize; 2])> {
    let mul = |[a, b]: [usize; 2], [c, d]: [usize; 2]| [a * c, b * d];
    let mut channels = stem.out_channels().unwrap_or_default();
    let mut stride = stem.stride();
    let mut maps = vec![(channels, stride)];
    if let Some(pool) = stem_pool {
        channels = pool.out_channels_for(channels);
        stride = mul(stride, pool.stride());
    }
    for stage in stages {
        channels = stage.out_channels_for(channels);
        stride = mul(stride, stage.stride());
        maps.push((channels, stride));
    }
    maps
}

impl ModuleInit<DenseBackbone> for DenseBackboneConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<DenseBackbone> {
        self.try_validate()?;
        Ok(match self {
            Self::ConvNet(c) => DenseBackbone::ConvNet(c.try_init(device)?),
        })
    }
}

/// A dense model's backbone: images to feature maps at increasing strides.
///
/// Built by [`DenseBackboneConfig`].
#[derive(Module, Debug)]
pub enum DenseBackbone {
    /// A headless conv net.
    ConvNet(ConvNetModel),
}

impl DenseBackbone {
    /// Each feature map's channels and total stride.
    fn feature_maps(&self) -> Vec<(usize, [usize; 2])> {
        match self {
            Self::ConvNet(net) => {
                conv_net_feature_maps(&net.stem, net.stem_pool.as_ref(), &net.stages)
            }
        }
    }

    /// The feature maps, in order (a conv net's
    /// [`stage_maps`](ConvNetModel::stage_maps)).
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]`, in any float dtype:
    ///   cast to the backbone's.
    pub fn feature_maps_of(
        &self,
        images: Tensor<4>,
    ) -> Vec<Tensor<4>> {
        match self {
            Self::ConvNet(net) => net.stage_maps(images),
        }
    }

    /// The image channels.
    pub fn in_channels(&self) -> usize {
        match self {
            Self::ConvNet(net) => ConvNetMeta::in_channels(net),
        }
    }

    /// The dtype the backbone computes in.
    pub fn preferred_dtype(&self) -> FloatDType {
        match self {
            Self::ConvNet(net) => net.preferred_dtype(),
        }
    }
}

/// [`DensePredictionModel`] Config.
///
/// Implements [`DensePredictionMeta`].
#[derive(Config, Debug)]
pub struct DensePredictionConfig {
    /// The backbone.
    pub backbone: DenseBackboneConfig,

    /// The backbone feature maps the fusion reads, finest first; strictly
    /// increasing indices into its feature maps.
    pub taps: Vec<usize>,

    /// The fusion over the tapped maps.
    pub fusion: PyramidFusionConfig,

    /// The heads over the fused levels, in order; their sets' names
    /// distinct.
    pub heads: Vec<DenseHeadConfig>,
}

impl DensePredictionConfig {
    /// Validates the model: each part valid; the taps strictly increasing
    /// within the backbone's feature maps; the tapped maps' channels the
    /// fusion's inputs, and its outputs every head's; at least one head, the
    /// heads' sets' names distinct.
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal), with a
    /// [`ConstraintError`] cause.
    pub fn try_validate(&self) -> BunsenResult<()> {
        const OWNER: &str = "DensePredictionConfig";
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
        let fusion_in = self.fusion.in_channels();
        if tapped != fusion_in {
            return Err(ConstraintError::new(
                OWNER,
                "fusion.in_channels",
                Rule::Relation {
                    lhs: ("the tapped maps' channels".into(), format!("{tapped:?}")),
                    op: "==",
                    rhs: ("fusion.in_channels".into(), format!("{fusion_in:?}")),
                },
            )
            .into());
        }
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
        let strides = self.level_strides();
        for (i, head) in self.heads.iter().enumerate() {
            if head.set_strides(&strides).is_none() {
                return Err(ConstraintError::custom(
                    OWNER,
                    format!("heads[{i}]"),
                    format!(
                        "the map's upsample does not divide the finest level's stride {:?}",
                        strides[0]
                    ),
                )
                .into());
            }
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

impl DensePredictionMeta for DensePredictionConfig {
    fn in_channels(&self) -> usize {
        self.backbone.in_channels()
    }

    fn taps(&self) -> Vec<usize> {
        self.taps.clone()
    }

    fn level_strides(&self) -> Vec<[usize; 2]> {
        let maps = self.backbone.feature_maps();
        self.taps.iter().map(|&t| maps[t].1).collect()
    }

    fn set_names(&self) -> Vec<&str> {
        self.heads.iter().flat_map(|h| h.set_names()).collect()
    }

    fn out_channels(&self) -> Vec<Vec<usize>> {
        self.heads.iter().flat_map(|h| h.out_channels()).collect()
    }

    fn set_strides(&self) -> Vec<Vec<[usize; 2]>> {
        let strides = self.level_strides();
        self.heads
            .iter()
            .flat_map(|h| {
                h.set_strides(&strides)
                    .expect("a validated config's upsamples divide the finest stride")
            })
            .collect()
    }
}

impl ModuleInit<DensePredictionModel> for DensePredictionConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<DensePredictionModel> {
        self.try_validate()?;
        Ok(DensePredictionModel {
            backbone: self.backbone.try_init(device).context("backbone")?,
            taps: self.taps.clone(),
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
/// a [`PyramidFusion`] over the tapped ones, and heads ([`DenseHead`]) over
/// the fused levels, each its named sets of raw maps. It returns the heads'
/// raw maps; turning them into predictions (boxes, masks) is a decoder's,
/// outside the model.
///
/// Built by [`DensePredictionConfig`].
/// Implements [`DensePredictionMeta`].
#[derive(Module, Debug)]
pub struct DensePredictionModel {
    /// The backbone.
    pub backbone: DenseBackbone,

    /// The backbone feature maps the fusion reads, finest first.
    #[module(skip)]
    pub taps: Vec<usize>,

    /// The fusion.
    pub fusion: PyramidFusion,

    /// The heads, in order.
    pub heads: Vec<DenseHead>,
}

impl DensePredictionMeta for DensePredictionModel {
    fn in_channels(&self) -> usize {
        self.backbone.in_channels()
    }

    fn taps(&self) -> Vec<usize> {
        self.taps.clone()
    }

    fn level_strides(&self) -> Vec<[usize; 2]> {
        let maps = self.backbone.feature_maps();
        self.taps.iter().map(|&t| maps[t].1).collect()
    }

    fn set_names(&self) -> Vec<&str> {
        self.heads.iter().flat_map(|h| h.set_names()).collect()
    }

    fn out_channels(&self) -> Vec<Vec<usize>> {
        self.heads.iter().flat_map(|h| h.out_channels()).collect()
    }

    fn set_strides(&self) -> Vec<Vec<[usize; 2]>> {
        let strides = self.level_strides();
        self.heads
            .iter()
            .flat_map(|h| h.set_strides(&strides))
            .collect()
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
    /// The backbone's tapped feature maps, finest first: the fusion's input.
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

    /// The fused levels, finest first: the heads' input.
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]`, in any float dtype.
    pub fn forward_levels(
        &self,
        images: Tensor<4>,
    ) -> Vec<Tensor<4>> {
        self.fusion.forward(self.forward_taps(images))
    }

    /// The heads' raw maps, each head's sets in turn.
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]`, in any float dtype;
    ///   each side a multiple of the coarsest level's stride, so every resample
    ///   meets its neighbour's resolution.
    ///
    /// # Returns
    ///
    /// `[set][map]`: each set's raw maps (a tower set's one per level),
    /// `[batch, out_channels[set][m], height / stride_m, width / stride_m]`
    /// for the set's [`set_strides`](DensePredictionMeta::set_strides).
    pub fn forward(
        &self,
        images: Tensor<4>,
    ) -> Vec<Vec<Tensor<4>>> {
        let levels = self.forward_levels(images);
        self.heads
            .iter()
            .flat_map(|h| h.forward(levels.clone()))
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
        nn::{
            BatchNormConfig,
            PaddingConfig2d,
            conv::{
                Conv2dConfig,
                ConvTranspose2dConfig,
            },
        },
        tensor::{
            Distribution,
            Tolerance,
        },
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            activation::BunsenActivationConfig,
            conv::ConvBlock2dConfig,
            images::{
                heads::PyramidTowerSetConfig,
                models::classifier_head::ClassifierHeadConfig,
                pyramid::{
                    PyramidDirection,
                    PyramidPassConfig,
                    PyramidResampleConfig,
                    PyramidStepConfig,
                },
            },
            maps::MapSeq2dConfig,
        },
        errors::testing::ErrorMatcher,
        support::testing::{
            cpu_device,
            seeded_tensor,
        },
    };

    /// A `k x k` conv block at `stride`, padded `k / 2`, normed, `SiLU`.
    fn conv(
        channels: [usize; 2],
        kernel: usize,
        stride: usize,
    ) -> MapSeq2dConfig {
        let pad = kernel / 2;
        MapSeq2dConfig::convs(vec![
            ConvBlock2dConfig::new(
                Conv2dConfig::new(channels, [kernel, kernel])
                    .with_stride([stride, stride])
                    .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                    .with_bias(false),
            )
            .with_norm(Some(BatchNormConfig::new(0).into()))
            .with_act(Some(BunsenActivationConfig::Silu))
            .match_norm_features(),
        ])
    }

    /// A headless conv net: a stem to 4 at stride 2, then three stages of
    /// one strided conv each, to 8, 16 and 32 (strides 4, 8, 16).
    fn backbone(classes: usize) -> ConvNetStructureConfig {
        ConvNetStructureConfig::new(
            conv([3, 4], 3, 2),
            vec![
                conv([4, 8], 3, 2),
                conv([8, 16], 3, 2),
                conv([16, 32], 3, 2),
            ],
            ClassifierHeadConfig::new(32, classes),
        )
    }

    /// Taps 1-3 (8, 16, 32 channels), a top-down pass to 12 and 6; two heads:
    /// towers of 5 box and 2 class channels, and a map of 3 `extra` channels
    /// (the coarser levels merged, a transposed conv to twice the finest
    /// level's resolution).
    fn config() -> DensePredictionConfig {
        let up = |[r#in, out]: [usize; 2]| {
            PyramidStepConfig::new(PyramidResampleConfig::Nearest(2), conv([r#in, out], 1, 1))
        };
        let tower = |r#in: usize, out: usize| conv([r#in, out], 3, 1);
        let levels = [6, 12, 32];
        DensePredictionConfig::new(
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
                        vec![conv([12, 6], 1, 1), conv([32, 6], 1, 1)],
                        conv([6, 4], 3, 1),
                    )
                    .with_upsample(Some(PyramidResampleConfig::Transposed(
                        ConvTranspose2dConfig::new([4, 3], [2, 2]).with_stride([2, 2]),
                    ))),
                ),
            ],
        )
    }

    #[test]
    fn test_meta() {
        let config = config();
        let model: DensePredictionModel = config.init(&cpu_device());
        for meta in [&config as &dyn DensePredictionMeta, &model] {
            assert_eq!(meta.in_channels(), 3);
            assert_eq!(meta.taps(), vec![1, 2, 3]);
            assert_eq!(meta.level_strides(), vec![[4, 4], [8, 8], [16, 16]]);
            assert_eq!(meta.set_names(), vec!["boxes", "classes", "extra"]);
            assert_eq!(
                meta.out_channels(),
                vec![vec![5, 5, 5], vec![2, 2, 2], vec![3]]
            );
            let levels = vec![[4, 4], [8, 8], [16, 16]];
            assert_eq!(
                meta.set_strides(),
                vec![levels.clone(), levels, vec![[2, 2]]],
                "a tower set's strides are the levels'; a map's the finest's over its upsample"
            );
        }
    }

    /// The forward is each head over the fusion over the tapped stage maps,
    /// the heads' sets in turn, each raw map at its stride.
    #[test]
    #[serial]
    fn test_forward_composes() {
        let device = cpu_device();
        let model: DensePredictionModel = config().init(&device);
        let images = seeded_tensor::<4>(5, [2, 3, 32, 48], Distribution::Default, &device);

        let DenseBackbone::ConvNet(net) = &model.backbone;
        let maps = net.stage_maps(images.clone());
        let taps: Vec<_> = [1, 2, 3].iter().map(|&t| maps[t].clone()).collect();
        let levels = model.fusion.forward(taps);
        let expected: Vec<_> = model
            .heads
            .iter()
            .flat_map(|h| h.forward(levels.clone()))
            .collect();
        assert_eq!(expected.len(), 3);

        let out = model.forward(images);
        for ((set, expected), strides) in out.into_iter().zip(expected).zip(model.set_strides()) {
            assert_eq!(set.len(), strides.len());
            for ((map, expected), [sh, sw]) in set.into_iter().zip(expected).zip(strides) {
                assert_eq!(map.dims()[2..], [32 / sh, 48 / sw]);
                map.into_data()
                    .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::default());
            }
        }
    }

    /// Empty, out-of-range or unordered taps; taps the fusion does not take;
    /// no heads, a fusion a head does not take, or two sets of one name; a
    /// backbone with a classifier or pre-pool layers are `Illegal`.
    #[test]
    fn test_illegal() {
        let with = |f: fn(&mut DensePredictionConfig)| {
            let mut config = config();
            f(&mut config);
            config.try_validate()
        };
        ErrorMatcher::illegal()
            .constraint("DensePredictionConfig", "taps")
            .assert_err(&with(|c| c.taps.clear()));
        ErrorMatcher::illegal()
            .constraint("DensePredictionConfig", "taps[2]")
            .assert_err(&with(|c| c.taps = vec![1, 2, 4]));
        ErrorMatcher::illegal()
            .constraint("DensePredictionConfig", "taps")
            .assert_err(&with(|c| c.taps = vec![2, 1, 3]));
        ErrorMatcher::illegal()
            .constraint("DensePredictionConfig", "fusion.in_channels")
            .assert_err(&with(|c| c.taps = vec![0, 2, 3]));
        ErrorMatcher::illegal()
            .constraint("DensePredictionConfig", "heads[0].in_channels")
            .assert_err(&with(|c| {
                c.fusion.passes[0].steps[1].fuse = conv([12 + 8, 7], 1, 1);
            }));
        ErrorMatcher::illegal()
            .constraint("DensePredictionConfig", "heads")
            .assert_err(&with(|c| c.heads.clear()));
        ErrorMatcher::illegal()
            .constraint("DensePredictionConfig", "heads[1]")
            .message_contains("does not divide")
            .assert_err(&with(|c| {
                let DenseHeadConfig::Map(map) = &mut c.heads[1] else {
                    panic!("a map head");
                };
                map.upsample = Some(PyramidResampleConfig::Transposed(
                    ConvTranspose2dConfig::new([4, 3], [8, 8]).with_stride([8, 8]),
                ));
            }));
        ErrorMatcher::illegal()
            .constraint("DensePredictionConfig", "heads")
            .message_contains("\"boxes\"")
            .assert_err(&with(|c| {
                let first = c.heads[0].clone();
                c.heads.push(first);
            }));
        ErrorMatcher::illegal()
            .constraint("DensePredictionConfig", "backbone.head")
            .assert_err(&with(|c| {
                c.backbone = DenseBackboneConfig::ConvNet(backbone(10))
            }));
        ErrorMatcher::illegal()
            .constraint("DensePredictionConfig", "backbone.pre_pool")
            .assert_err(&with(|c| {
                c.backbone = DenseBackboneConfig::ConvNet(backbone(0).with_pre_pool(Some(conv(
                    [32, 32],
                    1,
                    1,
                ))));
            }));
    }
}
