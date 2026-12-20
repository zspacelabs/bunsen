//! The conv net: its resolved structure and the model.

use alloc::{
    format,
    string::String,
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
            drop::rate_table::linear_drop_path_rate_schedule,
            models::{
                classifier_head::{
                    ClassifierHead,
                    ClassifierHeadConfig,
                },
                conv_net::{
                    GlobalPool2d,
                    GlobalPool2dConfig,
                },
            },
        },
        maps::{
            MapResidual2d,
            MapResidual2dConfig,
            MapSeq2d,
            MapSeq2dConfig,
            MapSeq2dMeta,
            MapStep2d,
            MapStep2dConfig,
        },
    },
    burner::module::{
        CanonicalKeys,
        CoercesInput,
        InputDTypes,
        ModuleInit,
        Rekey,
        ResultDType,
        module_float_dtype,
    },
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
        WithOkOrPanic,
    },
    ops::drop::DropBlockOptions,
    support::validators::try_probability,
};

/// The view shared by [`ConvNetStructureConfig`] and [`ConvNetModel`]: what a
/// caller reads back without walking the stages.
pub trait ConvNetMeta {
    /// The image channels the stem takes.
    fn in_channels(&self) -> usize;

    /// The number of stages.
    fn num_stages(&self) -> usize;

    /// The channels of the map the pool reads: the last stage's, or the
    /// pre-pool layer's.
    fn d_features(&self) -> usize;

    /// The classes of the head.
    fn num_classes(&self) -> usize;

    /// Each feature map's channels and total stride, `[height, width]`: the
    /// stem's convs' (before its pool), then each stage's output. The shapes
    /// of the maps [`ConvNetModel::stage_maps`] returns, in its order.
    fn stage_map_shapes(&self) -> Vec<(usize, [usize; 2])>;
}

/// A net's sequences in order: the stem, its pool, the stages, the pre-pool
/// layers; each with its field and index.
fn chain<'a, S: MapSeq2dMeta>(
    stem: &'a S,
    stem_pool: Option<&'a S>,
    stages: &'a [S],
    pre_pool: Option<&'a S>,
) -> Vec<(&'static str, usize, &'a S)> {
    let mut seqs = vec![("stem", 0, stem)];
    seqs.extend(stem_pool.map(|s| ("stem_pool", 0, s)));
    seqs.extend(stages.iter().enumerate().map(|(i, s)| ("stages", i, s)));
    seqs.extend(pre_pool.map(|s| ("pre_pool", 0, s)));
    seqs
}

/// The stage maps' channels and total strides: the stem's, then each
/// stage's, the stem's pool scaling those after it.
fn stage_map_shapes<S: MapSeq2dMeta>(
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

/// The channels out of a chain of sequences, from the stem's.
fn chain_out_channels<S: MapSeq2dMeta>(seqs: &[(&'static str, usize, &S)]) -> usize {
    seqs.iter().fold(0, |c, (_, _, s)| {
        s.in_channels()
            .or((c != 0).then_some(c))
            .map_or(c, |c| s.out_channels_for(c))
    })
}

/// [`ConvNetModel`]'s structure: the stem, its pool, every stage's steps,
/// the pre-pool layers, the global pool and the head.
///
/// The structure of the conv net's [Stacked
/// config](crate::burner::module::ModuleInit#stacked-config):
/// [`ConvNetContractConfig`](super::ConvNetContractConfig) and the families'
/// policies lower to it. It is the tree, step by step, for building a net no
/// policy names: edit it, then `init` it. `try_init` checks that it chains.
///
/// Implements [`ConvNetMeta`].
///
/// ## Discussion
///
/// A net of no stages, a stem alone, is the hybrid `ViT`'s smallest backbone.
#[derive(Config, Debug)]
pub struct ConvNetStructureConfig {
    /// The stem's convs.
    pub stem: MapSeq2dConfig,

    /// The stem's pool; none when `None`.
    #[config(default = "None")]
    pub stem_pool: Option<MapSeq2dConfig>,

    /// The stages, in order: residual steps, the first of each taking the
    /// stage's stride.
    pub stages: Vec<MapSeq2dConfig>,

    /// The layers between the last stage and the global pool; none when
    /// `None`.
    #[config(default = "None")]
    pub pre_pool: Option<MapSeq2dConfig>,

    /// The global pool over the pre-pool map.
    #[config(default = "GlobalPool2dConfig::Avg")]
    pub pool: GlobalPool2dConfig,

    /// The classifier head, over the pooled features.
    pub head: ClassifierHeadConfig,
}

impl ConvNetStructureConfig {
    fn chain(&self) -> Vec<(&'static str, usize, &MapSeq2dConfig)> {
        chain(
            &self.stem,
            self.stem_pool.as_ref(),
            &self.stages,
            self.pre_pool.as_ref(),
        )
    }
}

impl ConvNetMeta for ConvNetStructureConfig {
    fn in_channels(&self) -> usize {
        self.stem.in_channels().unwrap_or_default()
    }

    fn num_stages(&self) -> usize {
        self.stages.len()
    }

    fn d_features(&self) -> usize {
        chain_out_channels(&self.chain())
    }

    fn num_classes(&self) -> usize {
        self.head.num_classes
    }

    fn stage_map_shapes(&self) -> Vec<(usize, [usize; 2])> {
        stage_map_shapes(&self.stem, self.stem_pool.as_ref(), &self.stages)
    }
}

impl ConvNetStructureConfig {
    /// Checks the tree: every sequence valid (there may be no stages: a stem
    /// alone), the stem fixing the image channels, each sequence chaining
    /// into the next, and the pooled features into a head that is not
    /// distilled.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause; a sequence's own error under a frame naming
    /// it.
    pub fn try_validate(&self) -> BunsenResult<()> {
        const OWNER: &str = "ConvNetStructureConfig";
        let seqs = self.chain();
        let Some(mut channels) = self.stem.in_channels() else {
            return Err(ConstraintError::custom(
                OWNER,
                "stem",
                "the stem fixes the image channels (it opens with a conv)",
            )
            .into());
        };
        for (field, idx, seq) in &seqs {
            let field = match *field {
                "stages" => format!("stages[{idx}]").into(),
                field => field.into(),
            };
            channels = seq.try_out_channels_at(OWNER, field, channels)?;
        }
        let pooled = self.pool.pooled_features(self.d_features());
        if self.head.d_features != pooled {
            return Err(ConstraintError::new(
                OWNER,
                "head",
                Rule::Relation {
                    lhs: (
                        "head.d_features".into(),
                        format!("{}", self.head.d_features),
                    ),
                    op: "==",
                    rhs: ("the pooled features".into(), format!("{pooled}")),
                },
            )
            .into());
        }
        if self.head.distilled {
            return Err(ConstraintError::custom(
                OWNER,
                "head.distilled",
                "a conv net's head reads one pooled vector, not a distillation token",
            )
            .into());
        }
        Ok(())
    }

    /// Checks the tree as [`try_validate`](Self::try_validate) does, and that
    /// it is only what a backbone read through [`ConvNetModel::stage_maps`]
    /// runs: it ends at its last stage (no pre-pool layers) and is headless
    /// (`num_classes` 0).
    ///
    /// # Errors
    ///
    /// As [`try_validate`](Self::try_validate);
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause naming `pre_pool` or `head`, for pre-pool
    /// layers or a head of any classes.
    pub fn try_validate_as_backbone(&self) -> BunsenResult<()> {
        const OWNER: &str = "ConvNetStructureConfig";
        self.try_validate()?;
        if self.pre_pool.is_some() {
            return Err(ConstraintError::custom(
                OWNER,
                "pre_pool",
                "a backbone ends at its last stage: no pre-pool layers",
            )
            .into());
        }
        if self.num_classes() != 0 {
            return Err(ConstraintError::custom(
                OWNER,
                "head",
                format!(
                    "a backbone is headless (num_classes 0), not {}",
                    self.num_classes()
                ),
            )
            .into());
        }
        Ok(())
    }

    /// Stage `stage`'s residual steps (its units), in order.
    ///
    /// # Panics
    ///
    /// If there is no stage `stage`.
    pub fn units(
        &self,
        stage: usize,
    ) -> impl Iterator<Item = &MapResidual2dConfig> {
        self.stages[stage]
            .steps
            .iter()
            .filter_map(|step| match step {
                MapStep2dConfig::Residual(unit) => Some(unit),
                _ => None,
            })
    }

    /// The pre-pool map's size for `[height, width]` images: the images
    /// through every sequence's
    /// [output resolution](MapSeq2dMeta::try_output_resolution).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for images some
    /// step's window doesn't fit.
    pub fn try_feature_size(
        &self,
        image_size: [usize; 2],
    ) -> BunsenResult<[usize; 2]> {
        self.chain()
            .iter()
            .try_fold(image_size, |size, (_, _, seq)| {
                seq.try_output_resolution(size)
            })
    }
}

/// The standard `DropBlock` schedule of a conv net: timm's `drop_blocks`.
///
/// The second-to-last stage's drops and the last stage's get `drop_prob`,
/// each with its own block size and gamma scale; the other stages' are off.
/// A `drop_prob` of 0 turns every drop off.
#[derive(Config, Debug)]
pub struct ConvNetDropBlockConfig {
    /// The drop probability of the last two stages' drops.
    pub drop_prob: f64,

    /// The block size of the second-to-last and the last stage's drops.
    #[config(default = "[5, 3]")]
    pub block_size: [usize; 2],

    /// The gamma scale of the second-to-last and the last stage's drops.
    #[config(default = "[0.25, 1.0]")]
    pub gamma_scale: [f64; 2],
}

impl ConvNetDropBlockConfig {
    /// The schedule's options for a net of `num_stages`, one entry per
    /// stage, `None` for a stage whose drops are off.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) if `drop_prob` is
    /// not a probability, or if it is above 0 and `num_stages` is below 2.
    pub fn try_stage_options(
        &self,
        num_stages: usize,
    ) -> BunsenResult<Vec<Option<DropBlockOptions>>> {
        let drop_prob = try_probability(self.drop_prob).context("drop_prob")?;
        let mut options = vec![None; num_stages];
        if drop_prob > 0.0 {
            if num_stages < 2 {
                return Err(ConstraintError::out_of_range(
                    "ConvNetDropBlockConfig",
                    "num_stages",
                    num_stages,
                    ">= 2: the schedule drops in the last two stages",
                )
                .into());
            }
            for (i, slot) in options[num_stages - 2..].iter_mut().enumerate() {
                *slot = DropBlockOptions::default()
                    .with_drop_prob(drop_prob)
                    .with_block_size(self.block_size[i])
                    .with_gamma_scale(self.gamma_scale[i])
                    .into();
            }
        }
        Ok(options)
    }
}

impl ModuleInit<ConvNetModel> for ConvNetStructureConfig {
    /// Builds the model.
    ///
    /// # Errors
    ///
    /// As [`try_validate`](ConvNetStructureConfig::try_validate).
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<ConvNetModel> {
        self.try_validate()?;
        let seq = |seq: &MapSeq2dConfig| seq.try_init(device);
        Ok(ConvNetModel {
            stem: seq(&self.stem)?,
            stem_pool: self.stem_pool.as_ref().map(seq).transpose()?,
            stages: self.stages.iter().map(seq).collect::<BunsenResult<_>>()?,
            pre_pool: self.pre_pool.as_ref().map(seq).transpose()?,
            pool: self.pool.try_init(device)?,
            head: self.head.try_init(device)?,
        })
    }
}

/// The generic conv net: a stem and its pool, stages of residual steps, the
/// layers before the pool, a [`GlobalPool2d`] and a [`ClassifierHead`]; each
/// of the first four a [`MapSeq2d`].
///
/// Every conv-net family is this type, built from its policy.
/// [`forward`](Self::forward) maps `[batch, in_channels, height, width]`
/// images to `[batch, num_classes]` logits;
/// [`feature_map`](Self::feature_map),
/// [`pooled_features`](Self::pooled_features) and
/// [`stage_maps`](Self::stage_maps) are the steps on the way.
///
/// Implements [`ConvNetMeta`] and [`CanonicalKeys`]: its loaders map
/// checkpoints onto the canonical names (`stem.convs.{k}`, `stem.pool`,
/// `stages.{i}.units.{j}.convs.{k}`, `.pre`, `.shortcut`, `.attn`,
/// `final_conv`, `head.fc`), and the model maps those onto its steps.
///
/// ## Discussion
///
/// A `ResNet` is one: the `ResNet` kit's `ResNetContractConfig::init` returns
/// one, its [`feature_map`](Self::feature_map) at a stride of 32.
///
/// [`stage_maps`](Self::stage_maps) is timm's `feature_info`. The two
/// schedules are timm's, from its `resnet.py`:
///
/// - [`try_with_stochastic_path_depth`](Self::try_with_stochastic_path_depth)
///   is the stochastic-depth rule of `make_blocks`. timm divides by zero on a
///   net of one residual, where this gives 0.
/// - [`try_with_stochastic_drop_block`](Self::try_with_stochastic_drop_block)
///   is the rule of `drop_blocks`. timm picks stages 3 and 4 by position, so a
///   net without them gets no `DropBlock` there; this takes the last two stages
///   instead, the same stages on a 4-stage net, and rejects a nonzero
///   `drop_prob` on a net with fewer than 2 stages rather than ignore it.
///
/// A residual nested in an aggregation's chain, as in `YOLOv8`, takes a
/// drop-path rate too; a net whose units have no drop site, as `YOLOv8`'s,
/// has nowhere to drop blocks.
#[derive(Module, Debug)]
pub struct ConvNetModel {
    /// The stem's convs.
    pub stem: MapSeq2d,

    /// The stem's pool.
    pub stem_pool: Option<MapSeq2d>,

    /// The stages, in order.
    pub stages: Vec<MapSeq2d>,

    /// The layers between the last stage and the global pool.
    pub pre_pool: Option<MapSeq2d>,

    /// The global pool over the pre-pool map.
    pub pool: GlobalPool2d,

    /// The classifier head, over the pooled features.
    pub head: ClassifierHead,
}

impl ConvNetModel {
    fn chain(&self) -> Vec<(&'static str, usize, &MapSeq2d)> {
        chain(
            &self.stem,
            self.stem_pool.as_ref(),
            &self.stages,
            self.pre_pool.as_ref(),
        )
    }
}

impl ConvNetMeta for ConvNetModel {
    fn in_channels(&self) -> usize {
        self.stem.in_channels().unwrap_or_default()
    }

    fn num_stages(&self) -> usize {
        self.stages.len()
    }

    fn d_features(&self) -> usize {
        chain_out_channels(&self.chain())
    }

    fn num_classes(&self) -> usize {
        self.head.num_classes()
    }

    fn stage_map_shapes(&self) -> Vec<(usize, [usize; 2])> {
        stage_map_shapes(&self.stem, self.stem_pool.as_ref(), &self.stages)
    }
}

/// Whether a step is a conv of a unit's canonical `convs` list: a conv
/// block, a pre-activation conv, or a mixer.
fn is_unit_conv(step: &MapStep2d) -> bool {
    matches!(
        step,
        MapStep2d::Conv(_)
            | MapStep2d::PreActConv(_)
            | MapStep2d::Res2(_)
            | MapStep2d::SplitAttn(_)
            | MapStep2d::SelectiveKernel(_)
    )
}

/// The record path of each step of `seq` that `keep` keeps, in order, under
/// `at` (`{at}steps.{idx}.`); a drop's wrapped steps are its own, under
/// `{at}steps.{idx}.inner.`.
fn step_paths(
    seq: &MapSeq2d,
    at: &str,
    keep: &impl Fn(&MapStep2d) -> bool,
) -> Vec<String> {
    seq.steps
        .iter()
        .enumerate()
        .flat_map(|(idx, step)| match step {
            MapStep2d::Drop(drop) => {
                step_paths(&drop.inner, &format!("{at}steps.{idx}.inner."), keep)
            }
            step if keep(step) => vec![format!("{at}steps.{idx}.")],
            _ => vec![],
        })
        .collect()
}

/// Renames `{from}.` onto the path of `seq`'s first conv, under `{to}.`;
/// names kept when it has none.
fn rename_to_conv(
    rekey: Rekey,
    from: &str,
    to: &str,
    seq: Option<&MapSeq2d>,
) -> Rekey {
    match seq.and_then(|seq| {
        step_paths(seq, &format!("{to}."), &is_unit_conv)
            .into_iter()
            .next()
    }) {
        Some(path) => rekey.rename(format!("{from}."), path),
        None => rekey,
    }
}

/// A residual unit's canonical names onto its steps: `convs.{k}` is the
/// path's `k`th conv (or mixer, inside its drop), `attn` its channel
/// attention, `shortcut` the projection's conv, `pre` its own.
fn unit_canonical_rekey(unit: &MapResidual2d) -> Rekey {
    let convs = step_paths(&unit.path, "path.", &is_unit_conv);
    let attn = step_paths(&unit.path, "path.", &|s| {
        matches!(s, MapStep2d::ChannelAttention(_))
    });
    let rekey = convs
        .into_iter()
        .enumerate()
        .fold(Rekey::keep_rest(), |rekey, (k, path)| {
            rekey.rename(format!("convs.{k}."), path)
        });
    let rekey = match attn.into_iter().next() {
        Some(path) => rekey.rename("attn.", path),
        None => rekey,
    };
    rename_to_conv(rekey, "shortcut", "shortcut", unit.shortcut.as_ref())
}

impl CanonicalKeys for ConvNetModel {
    /// The conv net's record layout from before its stages were step
    /// sequences: `stem.convs.{k}` is the stem's step `k`, `stem.pool` the
    /// stem pool's conv, `stages.{i}.units.{j}` stage `i`'s step `j` (each
    /// unit's names onto its residual's steps), and `final_conv` the
    /// pre-pool step.
    fn canonical_rekey(&self) -> Rekey {
        let rekey = Rekey::keep_rest().rename("stem.convs.", "stem.steps.");
        let rekey = rename_to_conv(rekey, "stem.pool", "stem_pool", self.stem_pool.as_ref());
        let rekey = match &self.pre_pool {
            Some(_) => rekey.rename("final_conv.", "pre_pool.steps.0."),
            None => rekey,
        };
        self.stages
            .iter()
            .enumerate()
            .fold(rekey, |rekey, (i, stage)| {
                stage
                    .steps
                    .iter()
                    .enumerate()
                    .fold(rekey, |rekey, (j, step)| match step {
                        MapStep2d::Residual(unit) => rekey.mount(
                            format!("stages.{i}.units.{j}."),
                            format!("stages.{i}.steps.{j}."),
                            unit_canonical_rekey(unit),
                        ),
                        _ => rekey,
                    })
            })
    }
}

impl InputDTypes for ConvNetModel {
    /// The dtype its parameters were loaded in (its stem's), and so the one
    /// it computes in; f32 for a stem with none.
    fn preferred_dtype(&self) -> FloatDType {
        module_float_dtype(&self.stem).unwrap_or(FloatDType::F32)
    }
}

/// Its image entry points ([`forward`](ConvNetModel::forward),
/// [`feature_map`](ConvNetModel::feature_map),
/// [`pooled_features`](ConvNetModel::pooled_features),
/// [`stage_maps`](ConvNetModel::stage_maps)) cast their images to its
/// dtype: an f32 batch into a model held in f16 computes in f16.
impl CoercesInput for ConvNetModel {}

impl ResultDType for ConvNetModel {
    /// Its own, whatever the input's.
    fn result_dtype(
        &self,
        _input: FloatDType,
    ) -> FloatDType {
        self.preferred_dtype()
    }
}

impl ConvNetModel {
    /// Every stage's residuals, nested ones included (an aggregation's
    /// chain's), in forward order ([`MapSeq2d::residuals`]).
    pub fn residuals(&self) -> impl Iterator<Item = &MapResidual2d> {
        self.stages.iter().flat_map(|stage| stage.residuals())
    }

    /// The logits: the head over the pre-pool map.
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]`, in any float dtype:
    ///   cast to the model's ([`CoercesInput`]).
    ///
    /// # Returns
    ///
    /// `[batch, num_classes]`; for a headless model, its pooled features.
    pub fn forward(
        &self,
        images: Tensor<4>,
    ) -> Tensor<2> {
        #[cfg(any(debug_assertions, test))]
        let [batch] = self.unpack_images(&images);
        let logits = self
            .head
            .forward(self.pool.forward(self.feature_map(images)));
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "d_output"],
            &logits.dims(),
            &[("batch", batch), ("d_output", self.head.d_output())]
        );
        logits
    }

    /// The batch of `images`, checked against the model's input:
    /// `[batch, in_channels, height, width]`, of any size.
    #[cfg(any(debug_assertions, test))]
    fn unpack_images(
        &self,
        images: &Tensor<4>,
    ) -> [usize; 1] {
        crate::contracts::unpack_shape_contract!(
            ["batch", "in_channels", _, _],
            &images.dims(),
            &["batch"],
            &[("in_channels", self.in_channels())]
        )
    }

    /// The pre-pool map: the stem, its pool, every stage, and the pre-pool
    /// layers.
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]`, in any float dtype:
    ///   cast to the model's ([`CoercesInput`]).
    ///
    /// # Returns
    ///
    /// `[batch, d_features, height / stride, width / stride]`, each side
    /// rounded up.
    pub fn feature_map(
        &self,
        images: Tensor<4>,
    ) -> Tensor<4> {
        #[cfg(any(debug_assertions, test))]
        let [batch] = self.unpack_images(&images);
        let images = self.coerce_input(images);
        let x = self
            .chain()
            .iter()
            .fold(images, |x, (_, _, seq)| seq.forward(x));
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "d_features", _, _],
            &x.dims(),
            &[("batch", batch), ("d_features", self.d_features())]
        );
        x
    }

    /// The pooled features, the classifier's input: the pool, then the head's
    /// norm, if any.
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]`, in any float dtype:
    ///   cast to the model's ([`CoercesInput`]).
    ///
    /// # Returns
    ///
    /// `[batch, pooled]`: `d_features` wide, or twice it for a
    /// [`CatAvgMax`](super::GlobalPool2dConfig::CatAvgMax) pool.
    pub fn pooled_features(
        &self,
        images: Tensor<4>,
    ) -> Tensor<2> {
        #[cfg(any(debug_assertions, test))]
        let [batch] = self.unpack_images(&images);
        let pooled = self
            .head
            .pre_logits(self.pool.forward(self.feature_map(images)));
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "pooled"],
            &pooled.dims(),
            &[
                ("batch", batch),
                ("pooled", self.pool.pooled_features(self.d_features()))
            ]
        );
        pooled
    }

    /// The feature maps by stage: the stem's convs (before its pool), then
    /// each stage's output.
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]`, in any float dtype:
    ///   cast to the model's ([`CoercesInput`]).
    ///
    /// # Returns
    ///
    /// `num_stages + 1` maps, `[batch, channels, h, w]` each.
    pub fn stage_maps(
        &self,
        images: Tensor<4>,
    ) -> Vec<Tensor<4>> {
        #[cfg(any(debug_assertions, test))]
        let [batch] = self.unpack_images(&images);
        let stem = self.stem.forward(self.coerce_input(images));
        let mut maps = vec![stem.clone()];
        let mut x = match &self.stem_pool {
            Some(pool) => pool.forward(stem),
            None => stem,
        };
        for stage in &self.stages {
            x = stage.forward(x);
            maps.push(x.clone());
        }
        #[cfg(any(debug_assertions, test))]
        for map in &maps {
            crate::contracts::assert_shape_contract_periodically!(
                ["batch", _, _, _],
                &map.dims(),
                &[("batch", batch)]
            );
        }
        maps
    }

    /// The model with its head re-initialized for `num_classes` classes (0:
    /// headless).
    pub fn with_classes(
        self,
        num_classes: usize,
    ) -> Self {
        let device = self.devices()[0].clone();
        Self {
            head: self.head.with_classes(num_classes, &device),
            ..self
        }
    }

    /// Applies the linear stochastic-depth schedule to every residual with a
    /// shortcut, nested ones included ([`MapSeq2d::residuals`]: those in an
    /// aggregation's chain, and in a residual's path).
    ///
    /// Residual `i` of the net's `n` gets a drop-path probability of
    /// `drop_path_rate * i / (n - 1)`: 0 at the first, `drop_path_rate` at
    /// the last (and 0 for a net of one). This is the linear ramp
    /// [`linear_drop_path_rate_schedule`] gives. A residual without a shortcut
    /// ([`MapResidual2d::has_shortcut`]) has nothing to leave when its path
    /// drops, so it takes no rate and is not counted.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) if
    /// `drop_path_rate` is not a probability, or if it is above 0 and the net
    /// has no residual with a shortcut.
    pub fn try_with_stochastic_path_depth(
        self,
        drop_path_rate: f64,
    ) -> BunsenResult<Self> {
        let drop_path_rate = try_probability(drop_path_rate).context("drop_path_rate")?;
        let n = self.residuals().filter(|r| r.has_shortcut()).count();
        if drop_path_rate > 0.0 && n == 0 {
            return Err(ConstraintError::custom(
                "ConvNetModel",
                "drop_path_rate",
                "the net has no residual with a shortcut to drop a path of",
            )
            .into());
        }
        if n == 0 {
            return Ok(self);
        }
        let mut rates = linear_drop_path_rate_schedule(drop_path_rate, n).into_iter();
        Ok(self.map_stages(|stages| {
            stages
                .into_iter()
                .map(|stage| {
                    stage.map_residuals(&mut |unit| {
                        if unit.has_shortcut() {
                            unit.with_drop_path_prob(rates.next().expect("a rate per residual"))
                        } else {
                            unit
                        }
                    })
                })
                .collect()
        }))
    }

    /// The panicking twin of
    /// [`try_with_stochastic_path_depth`](Self::try_with_stochastic_path_depth).
    ///
    /// # Panics
    ///
    /// As its twin's errors.
    pub fn with_stochastic_path_depth(
        self,
        drop_path_rate: f64,
    ) -> Self {
        self.try_with_stochastic_path_depth(drop_path_rate)
            .ok_or_panic()
    }

    /// Applies the standard `DropBlock` schedule to the drops of the
    /// last two stages: [`ConvNetDropBlockConfig`] at `drop_prob`, with its
    /// default block sizes and gamma scales.
    ///
    /// The second-to-last stage's drops get a [`DropBlockOptions`] with
    /// `drop_prob`, a block size of 5 and a gamma scale of 0.25; the last
    /// stage's one with a block size of 3 and a gamma scale of 1.0. The other
    /// stages' drops are off, and a `drop_prob` of 0 turns every drop off. On
    /// a 4-stage net these are stages 3 and 4.
    ///
    /// The stages are the last two, not fixed positions, and a nonzero
    /// `drop_prob` on a net with fewer than 2 stages is rejected rather than
    /// ignored.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) if `drop_prob` is
    /// not a probability, or if it is above 0 and the model has fewer than 2
    /// stages; as
    /// [`try_with_drop_block_options`](Self::try_with_drop_block_options).
    pub fn try_with_stochastic_drop_block(
        self,
        drop_prob: f64,
    ) -> BunsenResult<Self> {
        let options =
            ConvNetDropBlockConfig::new(drop_prob).try_stage_options(self.stages.len())?;
        self.try_with_drop_block_options(options)
    }

    /// The panicking twin of
    /// [`try_with_stochastic_drop_block`](Self::try_with_stochastic_drop_block).
    ///
    /// # Panics
    ///
    /// As its twin's errors.
    pub fn with_stochastic_drop_block(
        self,
        drop_prob: f64,
    ) -> Self {
        self.try_with_stochastic_drop_block(drop_prob).ok_or_panic()
    }

    /// Sets each stage's drops, nested ones included
    /// ([`MapSeq2d::with_drop_block`]): `options` has one entry per stage,
    /// `None` turning them off (a drop probability of 0).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) if `options` does
    /// not have one entry per stage, or gives a nonzero drop probability to a
    /// stage with no drop ([`MapSeq2d::drops`]): a net whose units have no
    /// drop site has nowhere to drop blocks.
    pub fn try_with_drop_block_options(
        self,
        options: Vec<Option<DropBlockOptions>>,
    ) -> BunsenResult<Self> {
        const OWNER: &str = "ConvNetModel";
        if options.len() != self.stages.len() {
            return Err(ConstraintError::custom(
                OWNER,
                "options",
                format!(
                    "one per stage: {} for {} stages",
                    options.len(),
                    self.stages.len()
                ),
            )
            .into());
        }
        for (idx, (stage, options)) in self.stages.iter().zip(&options).enumerate() {
            let drops = options.as_ref().is_some_and(|o| o.drop_prob > 0.0);
            if drops && stage.drops().is_empty() {
                return Err(ConstraintError::custom(
                    OWNER,
                    "options",
                    format!("stage {idx} has no drop site to drop blocks at"),
                )
                .into());
            }
        }
        let off = DropBlockOptions::default().with_drop_prob(0.0);
        Ok(self.map_stages(|stages| {
            stages
                .into_iter()
                .zip(options)
                .map(|(stage, options)| stage.with_drop_block(options.as_ref().unwrap_or(&off)))
                .collect()
        }))
    }

    /// The panicking twin of
    /// [`try_with_drop_block_options`](Self::try_with_drop_block_options).
    ///
    /// # Panics
    ///
    /// As its twin's errors.
    pub fn with_drop_block_options(
        self,
        options: Vec<Option<DropBlockOptions>>,
    ) -> Self {
        self.try_with_drop_block_options(options).ok_or_panic()
    }

    /// Applies `f` to the stages.
    pub fn map_stages<F>(
        self,
        f: F,
    ) -> Self
    where
        F: FnOnce(Vec<MapSeq2d>) -> Vec<MapSeq2d>,
    {
        Self {
            stages: f(self.stages),
            ..self
        }
    }

    /// Freezes the stages (not the stem or the head): no gradients for their
    /// parameters.
    pub fn freeze_stages(self) -> Self {
        self.map_stages(|stages| stages.into_iter().map(|stage| stage.no_grad()).collect())
    }
}
