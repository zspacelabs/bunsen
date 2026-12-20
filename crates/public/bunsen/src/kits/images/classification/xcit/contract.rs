//! `XCiT`'s policy: conv stem, cross-covariance layers, class tail.

use alloc::{
    format,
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
        images::{
            models::classifier_head::ClassifierHeadConfig,
            patching::{
                conv_patch_embed::ConvPatchEmbedConfig,
                fourier_position::FourierPositionEncodingConfig,
                patch_embed::PatchEmbedMeta,
                prefix_tokens::PrefixTokensConfig,
            },
        },
        maps::MapSeq2dConfig,
        mlp::BunsenMlpConfig,
        norm::{
            BunsenLayerNormConfig,
            BunsenNormalizationConfig,
        },
        transformers::{
            attention::{
                class_attention::ClassAttentionConfig,
                cross_covariance::CrossCovarianceAttentionConfig,
            },
            encoders::cross_covariance::{
                CrossCovarianceBlockConfig,
                CrossCovarianceStackConfig,
                LocalPatchInteractionConfig,
            },
            models::vision_encoder::{
                ClassAttentionBlockConfig,
                ClassAttentionTailConfig,
                ClassAttentionUpdate,
                TokenPoolConfig,
                TokenPoolKind,
                VisionEncoderStructureConfig,
            },
        },
    },
    burner::module::ToStructureConfig,
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
    kits::images::classification::vit::VIT_NORM_EPSILON,
};

/// An `XCiT`'s policy, by timm's `Xcit` knobs, lowering to the generic
/// [`VisionEncoderStructureConfig`].
///
/// timm's `Xcit` embeds its images through a conv stem (`ConvPatchEmbed`:
/// `3x3` stride-2 convs, each with a batch norm, a `GELU` between them), adds
/// a Fourier position encoding of the patch grid (`PositionalEncodingFourier`),
/// and runs cross-covariance layers over the patches alone (`XCABlock`: an
/// attention over channels, a local patch interaction over the grid, an MLP,
/// each layer-scaled). Its class token joins after them, in class-attention
/// blocks that update every token (`ClassAttentionBlock`, with `tokens_norm`
/// or not), and the final norm follows them; the head reads the class token,
/// or the patch tokens' mean.
#[derive(Config, Debug)]
pub struct XCiTContractConfig {
    /// The side of the square images it takes.
    pub image_size: usize,

    /// The patch size: the stem's stride, 8 or 16.
    pub patch_size: usize,

    /// The token width.
    pub embed_dim: usize,

    /// The cross-covariance layers.
    pub depth: usize,

    /// The attention heads, of the layers and the class-attention blocks.
    pub num_heads: usize,

    /// The classes of the head; 0 for a headless model.
    pub num_classes: usize,

    /// The image channels.
    #[config(default = 3)]
    pub in_channels: usize,

    /// Every MLP's hidden width over the token width.
    #[config(default = 4.0)]
    pub mlp_ratio: f64,

    /// Whether the attentions' query, key and value projections have a
    /// bias.
    #[config(default = true)]
    pub qkv_bias: bool,

    /// The class-attention blocks (timm's `cls_attn_layers`).
    #[config(default = 2)]
    pub class_depth: usize,

    /// Whether a class-attention block's second norm is every token's, or
    /// the class token's alone (timm's `tokens_norm`).
    #[config(default = false)]
    pub tokens_norm: bool,

    /// Whether the Fourier position encoding is added (timm's
    /// `use_pos_embed`).
    #[config(default = true)]
    pub pos_embed: bool,

    /// The pool: the class token's, or the patch tokens' mean.
    #[config(default = "TokenPoolKind::Token")]
    pub global_pool: TokenPoolKind,

    /// Every norm but the batch norms (timm's `norm_layer`): the
    /// cross-covariance layers', the class-attention blocks' and the final
    /// one, each sized to the token width where it sits. A layer norm of
    /// [`VIT_NORM_EPSILON`] by default, as the `ViT`'s.
    #[config(default = "BunsenLayerNormConfig::new(0).with_epsilon(VIT_NORM_EPSILON).into()")]
    pub norm: BunsenNormalizationConfig,

    /// The activation (timm's `act_layer`): the MLPs', the conv stem's
    /// between its convs, and the local patch interactions'. `GELU` by
    /// default.
    #[config(default = "BunsenActivationConfig::Gelu")]
    pub act: BunsenActivationConfig,
}

impl XCiTContractConfig {
    /// The norms: [`norm`](Self::norm), sized to the token width.
    fn norm(&self) -> BunsenNormalizationConfig {
        self.norm.clone().with_num_features(self.embed_dim)
    }

    /// The MLPs: `mlp_ratio` wide, [`act`](Self::act), biased.
    fn mlp(&self) -> BunsenMlpConfig {
        let d = self.embed_dim;
        BunsenMlpConfig::new(d, (d as f64 * self.mlp_ratio) as usize, d)
            .with_act(self.act.clone())
            .with_bias(true)
    }

    /// The conv stem: `log2(patch_size)` `3x3` stride-2 convs, without bias,
    /// widening by twos to the token width, each with a batch norm, the
    /// [`act`](Self::act) between them. The batch norms are timm's fixed
    /// `BatchNorm2d` (`ConvPatchEmbed` takes no norm knob).
    fn stem(&self) -> MapSeq2dConfig {
        let n = self.patch_size.trailing_zeros() as usize;
        let widths: Vec<usize> = (0..=n)
            .map(|i| match i {
                0 => self.in_channels,
                i => self.embed_dim >> (n - i),
            })
            .collect();
        MapSeq2dConfig::convs(
            (0..n)
                .map(|i| {
                    ConvBlock2dConfig::new(
                        Conv2dConfig::new([widths[i], widths[i + 1]], [3, 3])
                            .with_stride([2, 2])
                            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                            .with_bias(false),
                    )
                    .with_norm(Some(BatchNormConfig::new(0).into()))
                    .with_act((i + 1 < n).then(|| self.act.clone()))
                })
                .collect(),
        )
    }
}

impl ToStructureConfig for XCiTContractConfig {
    type Structure = VisionEncoderStructureConfig;

    /// The conv stem's patch embedding, the Fourier position encoding (if
    /// any) over the patches, `depth` cross-covariance layers, and a
    /// class-attention tail of `class_depth` blocks that update every token;
    /// the head over the pool, with no norm of its own.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a patch size
    /// other than 8 or 16, a width the stem's halvings don't divide, no
    /// layers or class-attention blocks, or a pool other than the class
    /// token's or the patch tokens' mean; as the patch embedding's
    /// `try_validate`.
    fn try_to_structure(&self) -> BunsenResult<VisionEncoderStructureConfig> {
        let (d, heads, p) = (self.embed_dim, self.num_heads, self.patch_size);
        if p != 8 && p != 16 {
            return Err(ConstraintError::custom(
                "XCiTContractConfig",
                "patch_size",
                format!("patches of {p}: the conv stem strides to patches of 8 or 16"),
            )
            .into());
        }
        let halvings = 1 << (p.trailing_zeros() - 1);
        if d == 0 || !d.is_multiple_of(halvings) {
            return Err(ConstraintError::new(
                "XCiTContractConfig",
                "embed_dim",
                Rule::NotMultiple {
                    value: d,
                    of: format!("{halvings}, the stem's first width being embed_dim / {halvings}"),
                },
            )
            .into());
        }
        for (field, value) in [("depth", self.depth), ("class_depth", self.class_depth)] {
            if value == 0 {
                return Err(ConstraintError::zero_or_empty("XCiTContractConfig", field).into());
            }
        }
        if !matches!(self.global_pool, TokenPoolKind::Token | TokenPoolKind::Avg) {
            return Err(ConstraintError::custom(
                "XCiTContractConfig",
                "global_pool",
                format!(
                    "a {:?} pool: XCiT pools by its class token or the patch tokens' mean",
                    self.global_pool
                ),
            )
            .into());
        }
        let patch_embed = ConvPatchEmbedConfig::new([self.image_size; 2], self.stem());
        patch_embed.try_validate()?;
        let grid = patch_embed.patches_resolution();
        let tokens = PrefixTokensConfig::new(d, patch_embed.num_patches())
            .with_class_token(false)
            .with_pos_embed(false)
            .with_fourier_pos(
                self.pos_embed
                    .then(|| FourierPositionEncodingConfig::new(grid, d)),
            );
        let stack = CrossCovarianceStackConfig::uniform(
            self.depth,
            CrossCovarianceBlockConfig::new(
                CrossCovarianceAttentionConfig::new(d, heads).with_qkv_bias(self.qkv_bias),
                LocalPatchInteractionConfig::new(d).with_act(self.act.clone()),
                self.mlp().into(),
                self.norm(),
            ),
        );
        let block = ClassAttentionBlockConfig::new(
            ClassAttentionConfig::new(d, heads).with_qkv_bias(self.qkv_bias),
            self.mlp().into(),
            self.norm(),
        )
        .with_update(ClassAttentionUpdate::AllTokens {
            tokens_norm: self.tokens_norm,
        });
        Ok(VisionEncoderStructureConfig::new(
            patch_embed.into(),
            tokens,
            stack.into(),
            ClassifierHeadConfig::new(d, self.num_classes),
        )
        .with_pool(TokenPoolConfig::try_from_kind(self.global_pool)?)
        .with_class_tail(Some(ClassAttentionTailConfig::new(
            vec![block; self.class_depth],
            self.norm(),
        ))))
    }
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            conv::ConvBlock2d,
            maps::{
                MapStep2d,
                MapStep2dConfig,
            },
            transformers::models::vision_encoder::{
                VisionEncoderMeta,
                VisionEncoderModel,
                VisionPatchEmbed,
            },
        },
        burner::module::ModuleInit,
        errors::testing::ErrorMatcher,
        support::testing::{
            assert_config_eq,
            cpu_device,
        },
    };

    /// A tiny `XCiT`: 32x32 images, 32 wide, two layers of four heads, 5
    /// classes, in patches of `patch`.
    fn tiny(patch: usize) -> XCiTContractConfig {
        XCiTContractConfig::new(32, patch, 32, 2, 4, 5)
    }

    /// The conv stem strides to the patch size, widening by twos; the
    /// patches alone run through the cross-covariance layers, the Fourier
    /// encoding added; the class token is the tail's, whose blocks update
    /// every token; the head reads it, with no norm of its own.
    #[test]
    #[serial]
    fn test_lowering() {
        let device = cpu_device();
        for (patch, widths) in [(16, vec![4, 8, 16, 32]), (8, vec![8, 16, 32])] {
            let config = tiny(patch).with_tokens_norm(true);
            let model: VisionEncoderModel = config.init(&device);
            let VisionPatchEmbed::ConvStem(embed) = &model.patch_embed else {
                panic!("a conv stem");
            };
            let convs: Vec<&ConvBlock2d> = embed
                .stem
                .steps
                .iter()
                .map(|step| match step {
                    MapStep2d::Conv(block) => block,
                    other => panic!("a conv step, not {other:?}"),
                })
                .collect();
            let outs: Vec<usize> = convs.iter().map(|c| c.conv.weight.dims()[0]).collect();
            assert_eq!(outs, widths);
            assert!(convs.last().unwrap().act.is_none());
            assert_eq!(model.patch_embed.patch_size(), patch);
            assert!(model.tokens.fourier_pos.is_some());
            assert!(model.tokens.pos_embed.is_none());
            assert_eq!(model.stack.n_layers(), 2);
            let tail = model.class_tail.as_ref().unwrap();
            assert_eq!(tail.layers.len(), 2);
            for block in &tail.layers {
                assert_eq!(
                    block.update,
                    ClassAttentionUpdate::AllTokens { tokens_norm: true }
                );
            }
            assert_eq!(model.n_prefix(), 1);
            assert!(model.head.fc_norm.is_none());
        }
        let bare: VisionEncoderModel = tiny(16).with_pos_embed(false).init(&device);
        assert!(bare.tokens.fourier_pos.is_none());
    }

    /// The norm and the activation default to timm's (a layer norm of
    /// `1e-6`, `GELU`), the norm sized to the token width; a stated
    /// activation reaches the MLPs and the stem's convs but its last.
    #[test]
    fn test_norm_and_act_knobs() {
        let config = tiny(16);
        assert_config_eq(
            "norm",
            &config.norm(),
            &BunsenNormalizationConfig::from(BunsenLayerNormConfig::new(32).with_epsilon(1e-6)),
        );
        assert_config_eq("mlp act", &config.mlp().act, &BunsenActivationConfig::Gelu);

        let relu = tiny(16).with_act(BunsenActivationConfig::Relu);
        assert_config_eq("mlp act", &relu.mlp().act, &BunsenActivationConfig::Relu);
        let acts: Vec<Option<BunsenActivationConfig>> = relu
            .stem()
            .steps
            .iter()
            .map(|step| match step {
                MapStep2dConfig::Conv(block) => block.act.clone(),
                other => panic!("a conv step, not {other:?}"),
            })
            .collect();
        let want = [
            Some(BunsenActivationConfig::Relu),
            Some(BunsenActivationConfig::Relu),
            Some(BunsenActivationConfig::Relu),
            None,
        ];
        for (i, (got, want)) in acts.iter().zip(want).enumerate() {
            assert_config_eq(&format!("stem conv {i}"), got, &want);
        }
    }

    /// A patch size other than 8 or 16, a width the stem doesn't halve to, no
    /// layers or class blocks, and another pool are `Constraint`.
    #[test]
    fn test_refusals() {
        for (config, message) in [
            (tiny(4), "the conv stem strides to patches of 8 or 16"),
            (XCiTContractConfig::new(32, 16, 36, 2, 4, 5), "embed_dim"),
            (XCiTContractConfig::new(32, 16, 32, 0, 4, 5), "depth"),
            (tiny(16).with_class_depth(0), "class_depth"),
            (
                tiny(16).with_global_pool(TokenPoolKind::Max),
                "XCiT pools by its class token",
            ),
        ] {
            ErrorMatcher::constraint()
                .message_contains(message)
                .assert_err(&config.try_to_structure());
        }
    }
}
