//! The vision encoder: its structure and the model.

use alloc::{
    format,
    string::ToString,
    vec::Vec,
};

use burn::{
    config::Config,
    module::Module,
    prelude::Tensor,
    tensor::{
        Device,
        s,
    },
};

use super::{
    ClassAttentionTail,
    ClassAttentionTailConfig,
    TokenPool,
    TokenPoolKind,
    VisionBackbone,
    VisionBackboneConfig,
    VisionEncoderStack,
    VisionEncoderStackConfig,
    VisionPatchEmbed,
    VisionPatchEmbedConfig,
};
use crate::{
    blocks::{
        images::{
            models::{
                classifier_head::{
                    ClassifierHead,
                    ClassifierHeadConfig,
                },
                conv_net::ConvNetMeta,
            },
            patching::{
                patch_embed::PatchEmbedMeta,
                pos_embed_resample::PosEmbedResample,
                prefix_tokens::{
                    PrefixTokens,
                    PrefixTokensConfig,
                    PrefixTokensMeta,
                },
            },
        },
        transformers::models::vision_encoder::TokenPoolConfig,
    },
    burner::module::{
        CanonicalKeys,
        ModuleInit,
        Rekey,
    },
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
};

/// The view shared by [`VisionEncoderStructureConfig`] and
/// [`VisionEncoderModel`].
pub trait VisionEncoderMeta {
    /// The image channels it takes: the backbone's, or the patch
    /// embedding's.
    fn in_channels(&self) -> usize;

    /// The `[height, width]` of its own images: the ones its position
    /// table was learnt for, and the only ones it takes unless the table
    /// resamples ([`pos_resample`](Self::pos_resample)).
    fn image_size(&self) -> [usize; 2];

    /// The patch size, over the backbone's map when there is one.
    fn patch_size(&self) -> usize;

    /// The `[height, width]` of its own patch grid, its position table's.
    fn grid(&self) -> [usize; 2];

    /// How the position table meets another grid:
    /// [`Fixed`](PosEmbedResample::Fixed), the model takes its own
    /// [`image_size`](Self::image_size) alone; otherwise it takes any
    /// multiple of the patch size, the table resampled to the input's grid.
    fn pos_resample(&self) -> PosEmbedResample;

    /// The token width.
    fn d_model(&self) -> usize;

    /// The transformer layers.
    fn n_layers(&self) -> usize;

    /// The tokens before the patch grid in the output tokens
    /// ([`feature_tokens`](VisionEncoderModel::feature_tokens)): the prefix
    /// tokens', and a class-attention tail's class token.
    fn n_prefix(&self) -> usize;

    /// The classes of the head; 0 for a headless model.
    fn num_classes(&self) -> usize;
}

/// [`VisionEncoderModel`]'s structure: the conv backbone, if any, the patch
/// embedding, the prefix tokens and position embedding, the transformer, a
/// class-attention tail, if any, the token pool and the head.
///
/// A family's policy lowers to it. `try_init` checks
/// that the parts agree: one width, the tokens over the patch grid, a class
/// token for a class-token pool.
///
/// Implements [`VisionEncoderMeta`].
///
/// ## Discussion
///
/// The `ViT` kit's policy, `ViTContractConfig`, lowers to it; the hybrid
/// `ViT`'s conv net is its [`backbone`](Self::backbone). `CaiT` and `XCiT`
/// have a [`class_tail`](Self::class_tail).
#[derive(Config, Debug)]
pub struct VisionEncoderStructureConfig {
    /// The patch embedding: over the images, or the backbone's map; a
    /// strided patch conv or a conv stem.
    pub patch_embed: VisionPatchEmbedConfig,

    /// The prefix tokens and the position embedding.
    pub tokens: PrefixTokensConfig,

    /// The transformer: a decoder stack (its final norm `Identity` when the
    /// head normalises after its pool), or a cross-covariance stack over the
    /// patch grid.
    pub stack: VisionEncoderStackConfig,

    /// The pool over the output tokens; a [`Map`](TokenPoolConfig::Map) pool
    /// carries its attention.
    #[config(default = "TokenPoolConfig::Token")]
    pub pool: TokenPoolConfig,

    /// The head, over the pooled features: distilled for a
    /// [`Distilled`](TokenPoolKind::Distilled) pool.
    pub head: ClassifierHeadConfig,

    /// The conv backbone before the patch embedding (a hybrid's);
    /// none when `None`, the patch embedding cutting the images.
    #[config(default = "None")]
    pub backbone: Option<VisionBackboneConfig>,

    /// The class-attention tail after the transformer: its class token joins
    /// the output tokens there, so the prefix tokens have none, and its norm
    /// is the final one (the stack's is then `Identity`). `None` has none.
    #[config(default = "None")]
    pub class_tail: Option<ClassAttentionTailConfig>,
}

impl VisionEncoderMeta for VisionEncoderStructureConfig {
    fn in_channels(&self) -> usize {
        match &self.backbone {
            Some(backbone) => backbone.net.in_channels(),
            None => self.patch_embed.d_input(),
        }
    }

    fn image_size(&self) -> [usize; 2] {
        match &self.backbone {
            Some(backbone) => backbone.image_size,
            None => self.patch_embed.input_resolution(),
        }
    }

    fn patch_size(&self) -> usize {
        self.patch_embed.patch_size()
    }

    fn grid(&self) -> [usize; 2] {
        self.patch_embed.patches_resolution()
    }

    fn pos_resample(&self) -> PosEmbedResample {
        self.tokens.pos_resample
    }

    fn d_model(&self) -> usize {
        self.stack.d_model()
    }

    fn n_layers(&self) -> usize {
        self.stack.n_layers()
    }

    fn n_prefix(&self) -> usize {
        self.tokens.n_prefix() + usize::from(self.class_tail.is_some())
    }

    fn num_classes(&self) -> usize {
        self.head.num_classes
    }
}

impl VisionEncoderStructureConfig {
    /// Checks that the parts agree.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) when the patch
    /// embedding, the tokens, the transformer and the head are not one
    /// width; when the tokens' patches are not the patch grid's; when the
    /// pool reads more prefix tokens than there are, or the head is distilled
    /// and the pool not (or the other way); when a
    /// [`Map`](TokenPoolKind::Map) pool has no attention pool, or another
    /// kind has one; when the stack has attention-residual routes; when a
    /// class-attention tail has prefix tokens before the transformer, or
    /// another width; when a cross-covariance stack has prefix tokens (it
    /// runs over the patch grid alone); when a
    /// backbone's map is not the patch embedding's input (its channels and
    /// size); when the position table resamples
    /// ([`pos_resample`](VisionEncoderMeta::pos_resample)) under a conv
    /// backbone or a conv-stem patch embedding (the patch grid of another
    /// size is a strided patch conv's); or as the patch embedding's
    /// [`try_validate`](VisionPatchEmbedConfig::try_validate) and the backbone's
    /// [`try_validate`](VisionBackboneConfig::try_validate).
    pub fn try_validate(&self) -> BunsenResult<()> {
        let d = self.stack.d_model();
        let widths = [
            (
                "patch_embed",
                "its output width",
                self.patch_embed.d_output(),
            ),
            ("tokens", "d_model", self.tokens.d_model),
            ("head", "d_features", self.head.d_features),
        ]
        .into_iter()
        .chain(
            self.class_tail
                .as_ref()
                .map(|tail| ("class_tail", "d_model", tail.d_model())),
        )
        .chain(match &self.pool {
            TokenPoolConfig::Map(latent) => {
                Some(("pool", "the attention's d_model", latent.d_model))
            }
            _ => None,
        });
        for (part, width_name, width) in widths {
            if width != d {
                return Err(ConstraintError::new(
                    "VisionEncoderStructureConfig",
                    part,
                    Rule::Relation {
                        lhs: (width_name.into(), width.to_string()),
                        op: "==",
                        rhs: ("the stack's d_model".into(), d.to_string()),
                    },
                )
                .into());
            }
        }
        self.patch_embed.try_validate()?;
        if let Some(backbone) = &self.backbone {
            backbone.try_validate()?;
            let map = backbone.try_feature_size()?;
            let (channels, input) = (
                backbone.net.d_features(),
                self.patch_embed.input_resolution(),
            );
            if channels != self.patch_embed.d_input() || map != input {
                return Err(ConstraintError::new(
                    "VisionEncoderStructureConfig",
                    "backbone",
                    Rule::Relation {
                        lhs: (
                            "the backbone's map".into(),
                            format!("{channels} channels at {map:?}"),
                        ),
                        op: "==",
                        rhs: (
                            "the patch embedding's input".into(),
                            format!("{} channels at {input:?}", self.patch_embed.d_input()),
                        ),
                    },
                )
                .into());
            }
        }
        if self.tokens.n_patches != self.patch_embed.num_patches() {
            return Err(ConstraintError::new(
                "VisionEncoderStructureConfig",
                "tokens.n_patches",
                Rule::Relation {
                    lhs: ("tokens.n_patches".into(), self.tokens.n_patches.to_string()),
                    op: "==",
                    rhs: (
                        "the patch grid's patches".into(),
                        self.patch_embed.num_patches().to_string(),
                    ),
                },
            )
            .into());
        }
        if self.tokens.pos_resample.resamples() {
            let refused = match (&self.backbone, &self.patch_embed) {
                (Some(_), _) => Some("backbone"),
                (None, VisionPatchEmbedConfig::ConvStem(_)) => Some("patch_embed"),
                (None, VisionPatchEmbedConfig::Patches(_)) => None,
            };
            if let Some(part) = refused {
                return Err(ConstraintError::custom(
                    "VisionEncoderStructureConfig",
                    part,
                    "a resampled position table runs on a strided patch conv's grid over the \
                     images: no conv backbone and no conv stem",
                )
                .into());
            }
        }
        if self.class_tail.is_some() && self.tokens.n_prefix() != 0 {
            return Err(ConstraintError::custom(
                "VisionEncoderStructureConfig",
                "class_tail",
                format!(
                    "a class-attention tail brings the class token, after the transformer: \
                     the prefix tokens have {}, and must have none",
                    self.tokens.n_prefix()
                ),
            )
            .into());
        }
        self.pool.try_check(self.n_prefix())?;
        if self.head.distilled != (self.pool.kind() == TokenPoolKind::Distilled) {
            return Err(ConstraintError::custom(
                "VisionEncoderStructureConfig",
                "head.distilled",
                format!(
                    "a {:?} pool with a head that is {}distilled: a distilled head reads the \
                     distilled pool's two tokens",
                    self.pool.kind(),
                    if self.head.distilled { "" } else { "not " }
                ),
            )
            .into());
        }
        if self
            .stack
            .decoder()
            .is_some_and(|stack| stack.routes.is_some())
        {
            return Err(ConstraintError::custom(
                "VisionEncoderStructureConfig",
                "stack.routes",
                "a vision encoder's transformer has no attention-residual routes",
            )
            .into());
        }
        if self.stack.decoder().is_none() && self.tokens.n_prefix() != 0 {
            return Err(ConstraintError::custom(
                "VisionEncoderStructureConfig",
                "stack",
                format!(
                    "a cross-covariance stack runs over the patch grid alone: the prefix tokens \
                     have {}, and must have none",
                    self.tokens.n_prefix()
                ),
            )
            .into());
        }
        Ok(())
    }
}

impl ModuleInit<VisionEncoderModel> for VisionEncoderStructureConfig {
    /// Builds the model.
    ///
    /// # Errors
    ///
    /// As [`try_validate`](VisionEncoderStructureConfig::try_validate), and
    /// as each part's `try_init`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<VisionEncoderModel> {
        self.try_validate()?;
        Ok(VisionEncoderModel {
            backbone: self
                .backbone
                .as_ref()
                .map(|backbone| backbone.try_init(device))
                .transpose()?,
            patch_embed: self.patch_embed.try_init(device)?,
            tokens: self.tokens.try_init(device).context("the prefix tokens")?,
            stack: self.stack.try_init(device).context("the transformer")?,
            class_tail: self
                .class_tail
                .as_ref()
                .map(|tail| tail.try_init(device).context("the class-attention tail"))
                .transpose()?,
            pool: self.pool.try_init(self.n_prefix(), device)?,
            head: self.head.try_init(device).context("the head")?,
        })
    }
}

/// The generic vision encoder: a [`VisionPatchEmbed`] (after a
/// [`VisionBackbone`], for a hybrid), [`PrefixTokens`] with the learnt position
/// embedding, a [`VisionEncoderStack`] (bidirectional decoder layers, or
/// cross-covariance blocks), an optional [`ClassAttentionTail`], a
/// [`TokenPool`] and a [`ClassifierHead`].
///
/// [`forward`](Self::forward) maps `[batch, in_channels, height, width]`
/// images to `[batch, num_classes]` logits;
/// [`feature_tokens`](Self::feature_tokens),
/// [`pooled_features`](Self::pooled_features) and
/// [`layer_maps`](Self::layer_maps) are the steps on the way.
///
/// The model runs at its own image size, the position embedding's patch
/// grid; when its table resamples
/// ([`pos_resample`](VisionEncoderMeta::pos_resample)), at any multiple of
/// the patch size, the table resampled to the input's grid
/// ([`input_grid`](Self::input_grid)).
///
/// Implements [`VisionEncoderMeta`].
///
/// ## Discussion
///
/// Every `ViT` family is this type, built from its policy; `CaiT` and `XCiT`
/// have the class-attention tail. It is timm's `VisionTransformer`:
/// [`feature_tokens`](Self::feature_tokens) is timm's `forward_features`,
/// [`pooled_features`](Self::pooled_features) its
/// `forward_head(..., pre_logits=True)`, and [`layer_maps`](Self::layer_maps)
/// its `forward_intermediates`.
#[derive(Module, Debug)]
pub struct VisionEncoderModel {
    /// The conv backbone before the patch embedding, if any.
    pub backbone: Option<VisionBackbone>,

    /// The patch embedding.
    pub patch_embed: VisionPatchEmbed,

    /// The prefix tokens and the position embedding.
    pub tokens: PrefixTokens,

    /// The transformer.
    pub stack: VisionEncoderStack,

    /// The class-attention tail after the transformer, if any.
    pub class_tail: Option<ClassAttentionTail>,

    /// The pool over the output tokens.
    pub pool: TokenPool,

    /// The head, over the pooled features.
    pub head: ClassifierHead,
}

impl VisionEncoderMeta for VisionEncoderModel {
    fn in_channels(&self) -> usize {
        match &self.backbone {
            Some(backbone) => backbone.net.in_channels(),
            None => self.patch_embed.d_input(),
        }
    }

    fn image_size(&self) -> [usize; 2] {
        match &self.backbone {
            Some(backbone) => backbone.image_size,
            None => self.patch_embed.input_resolution(),
        }
    }

    fn patch_size(&self) -> usize {
        self.patch_embed.patch_size()
    }

    fn grid(&self) -> [usize; 2] {
        self.patch_embed.patches_resolution()
    }

    fn pos_resample(&self) -> PosEmbedResample {
        self.tokens.pos_resample()
    }

    fn d_model(&self) -> usize {
        self.stack.d_model()
    }

    fn n_layers(&self) -> usize {
        self.stack.n_layers()
    }

    fn n_prefix(&self) -> usize {
        self.tokens.n_prefix() + usize::from(self.class_tail.is_some())
    }

    fn num_classes(&self) -> usize {
        self.head.num_classes()
    }
}

/// The transformer's canonical names under `stack.` (its layers' `attn_norm`,
/// `attn.c_q`, `mlp.linear1`, …), the conv backbone's under `backbone.`, and
/// a conv stem's under `patch_embed.`; every other path is its own.
impl CanonicalKeys for VisionEncoderModel {
    fn canonical_rekey(&self) -> Rekey {
        Rekey::keep_rest()
            .mount_canonical("stack.", &self.stack)
            .mount_canonical("backbone.", &self.backbone)
            .mount_canonical("patch_embed.", &self.patch_embed)
    }
}

impl VisionEncoderModel {
    /// The logits: the head over the feature tokens; for a headless model,
    /// its pooled features.
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]`.
    ///
    /// # Returns
    ///
    /// `[batch, num_classes]`, or `[batch, d_model]` for a headless model.
    pub fn forward(
        &self,
        images: Tensor<4>,
    ) -> Tensor<2> {
        #[cfg(any(debug_assertions, test))]
        let batch = self.unpack_images(&images).0;
        let logits = self.logits(self.feature_tokens(images));
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "d_output"],
            &logits.dims(),
            &[("batch", batch), ("d_output", self.head.d_output())]
        );
        logits
    }

    /// The batch of `images` and their patch grid, checked against the
    /// model's input: `[batch, in_channels, height, width]`, the size as
    /// [`input_grid`](Self::input_grid) takes it.
    fn unpack_images(
        &self,
        images: &Tensor<4>,
    ) -> (usize, [usize; 2]) {
        let [batch, height, width] = crate::contracts::unpack_shape_contract!(
            ["batch", "in_channels", "height", "width"],
            &images.dims(),
            &["batch", "height", "width"],
            &[("in_channels", self.in_channels())]
        );
        (batch, self.input_grid([height, width]))
    }

    /// The patch grid of `[height, width]` images: the model's own grid at
    /// its own image size; when the position table resamples
    /// ([`pos_resample`](VisionEncoderMeta::pos_resample)), each side over
    /// the patch size.
    ///
    /// # Panics
    ///
    /// For another size than the model's own when the table does not
    /// resample; for a side that is not a positive multiple of the patch
    /// size when it does.
    pub fn input_grid(
        &self,
        size: [usize; 2],
    ) -> [usize; 2] {
        let own = self.image_size();
        if size == own {
            return self.grid();
        }
        assert!(
            self.pos_resample().resamples(),
            "{size:?} images: the model runs at its own size, {own:?} (its position table does \
             not resample)"
        );
        let p = self.patch_size();
        assert!(
            size.iter().all(|&side| side > 0 && side.is_multiple_of(p)),
            "{size:?} images: each side must be a positive multiple of the patch size, {p}"
        );
        size.map(|side| side / p)
    }

    /// The head's logits of the output tokens: the pool, then the head; for a
    /// distilled head, its two classifiers over the class and distillation
    /// tokens.
    ///
    /// # Arguments
    ///
    /// - `tokens`: `[batch, n_prefix + patches, d_model]`: the model's own
    ///   grid's patches, or any grid's when the position table resamples.
    pub fn logits(
        &self,
        tokens: Tensor<3>,
    ) -> Tensor<2> {
        #[cfg(any(debug_assertions, test))]
        {
            let [n] = crate::contracts::unpack_shape_contract!(
                ["batch", "n_tokens", "d_model"],
                &tokens.dims(),
                &["n_tokens"],
                &[("d_model", self.d_model())]
            );
            let [gh, gw] = self.grid();
            assert!(
                n == self.n_prefix() + gh * gw
                    || (self.pos_resample().resamples() && n > self.n_prefix()),
                "{n} tokens: {} prefix tokens before the patches ({gh}x{gw} at the model's own \
                 size)",
                self.n_prefix()
            );
        }
        if self.head.is_distilled() {
            let token = |i: usize| tokens.clone().slice(s![.., i..i + 1]).squeeze_dim::<2>(1);
            return self.head.forward_distilled(token(0), token(1));
        }
        self.head.forward(self.pool.forward(tokens))
    }

    /// The tokens into the transformer: the patches embedded, the prefix
    /// tokens before them, the position embedding added (resampled to the
    /// images' grid when it is not the model's own).
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]`, at a size
    ///   [`input_grid`](Self::input_grid) takes.
    ///
    /// # Returns
    ///
    /// `[batch, prefix + patches, d_model]`, with the prefix tokens'
    /// `prefix` ([`PrefixTokensMeta::n_prefix`]), the patches over
    /// [`input_grid`](Self::input_grid) row by row.
    pub fn embed(
        &self,
        images: Tensor<4>,
    ) -> Tensor<3> {
        let grid = self.unpack_images(&images).1;
        let x = match &self.backbone {
            Some(backbone) => backbone.forward(images),
            None => images,
        };
        match (self.patch_embed.patches(), grid == self.grid()) {
            // `try_validate` keeps a resampling table on a strided patch conv.
            (Some(patches), false) => {
                self.tokens
                    .forward_at(patches.forward_any_size(x), self.grid(), grid)
            }
            _ => self.tokens.forward(self.patch_embed.forward(x)),
        }
    }

    /// The output tokens, normalised: the
    /// transformer's, then a class-attention tail's, its class token first.
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]`.
    ///
    /// # Returns
    ///
    /// `[batch, n_prefix + patches, d_model]`: the prefix tokens, then the
    /// patch grid ([`input_grid`](Self::input_grid)), row by row.
    pub fn feature_tokens(
        &self,
        images: Tensor<4>,
    ) -> Tensor<3> {
        let grid = self.unpack_images(&images).1;
        let tokens = self.stack.forward(self.embed(images), grid);
        match &self.class_tail {
            Some(tail) => tail.forward(tokens),
            None => tokens,
        }
    }

    /// The pooled features, the classifier's input.
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]`.
    ///
    /// # Returns
    ///
    /// `[batch, d_model]`.
    pub fn pooled_features(
        &self,
        images: Tensor<4>,
    ) -> Tensor<2> {
        #[cfg(any(debug_assertions, test))]
        let batch = self.unpack_images(&images).0;
        let pooled = self
            .head
            .pre_logits(self.pool.forward(self.feature_tokens(images)));
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "d_model"],
            &pooled.dims(),
            &[("batch", batch), ("d_model", self.d_model())]
        );
        pooled
    }

    /// Each transformer layer's output as a map over the patch grid, its
    /// prefix tokens left out (no final norm; a class-attention tail's blocks
    /// are not among them).
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]`.
    ///
    /// # Returns
    ///
    /// `n_layers` maps, `[batch, d_model, grid_h, grid_w]` each, over
    /// [`input_grid`](Self::input_grid).
    pub fn layer_maps(
        &self,
        images: Tensor<4>,
    ) -> Vec<Tensor<4>> {
        let grid = self.unpack_images(&images).1;
        self.stack
            .layer_outputs(self.embed(images), grid)
            .into_iter()
            .map(|tokens| self.grid_map(tokens, grid))
            .collect()
    }

    /// The patch tokens of `tokens` as a `[batch, d_model, grid_h, grid_w]`
    /// map, the prefix left out.
    ///
    /// # Arguments
    ///
    /// - `tokens`: `[batch, prefix + patches, d_model]`: the output tokens
    ///   ([`n_prefix`](VisionEncoderMeta::n_prefix)), or the transformer's (the
    ///   prefix tokens' alone, without a class-attention tail's).
    /// - `grid`: `[grid_h, grid_w]`, the patches' grid: the model's own
    ///   ([`grid`](VisionEncoderMeta::grid)), or the images'
    ///   ([`input_grid`](Self::input_grid)).
    ///
    /// # Panics
    ///
    /// For another prefix.
    pub fn grid_map(
        &self,
        tokens: Tensor<3>,
        grid: [usize; 2],
    ) -> Tensor<4> {
        let [gh, gw] = grid;
        let n = tokens.dims()[1];
        let n_prefix = n.saturating_sub(gh * gw);
        assert!(
            n_prefix == self.n_prefix() || n_prefix == self.tokens.n_prefix(),
            "{n} tokens: the output's {} or the transformer's {} prefix tokens before {gh}x{gw} \
             patches",
            self.n_prefix(),
            self.tokens.n_prefix(),
        );
        let [batch, d] = crate::contracts::unpack_shape_contract!(
            ["batch", "n_prefix" + "grid_h" * "grid_w", "d_model"],
            &tokens.dims(),
            &["batch", "d_model"],
            &[("n_prefix", n_prefix), ("grid_h", gh), ("grid_w", gw)]
        );
        tokens
            .slice(s![.., n_prefix..n_prefix + gh * gw])
            .reshape([batch, gh, gw, d])
            .permute([0, 3, 1, 2])
    }

    /// The model with its head re-initialized for `num_classes` classes (0:
    /// headless).
    pub fn with_classes(
        self,
        num_classes: usize,
    ) -> Self {
        // A model has parameters (its transformer's), all on one device.
        let device = self.devices()[0].clone();
        Self {
            head: self.head.with_classes(num_classes, &device),
            ..self
        }
    }
}
