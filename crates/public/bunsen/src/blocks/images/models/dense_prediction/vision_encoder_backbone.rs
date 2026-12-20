//! A vision encoder as a dense model's backbone: its meta, config and module.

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
    blocks::transformers::models::vision_encoder::{
        TokenPoolConfig,
        VisionEncoderMeta,
        VisionEncoderModel,
        VisionEncoderStructureConfig,
    },
    burner::module::{
        CoercesInput,
        InputDTypes,
        ModuleInit,
        module_float_dtype,
    },
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
};

/// [`VisionEncoderDenseBackbone`] Meta: its feature maps, read from its
/// encoder.
///
/// Implemented by [`VisionEncoderDenseBackboneConfig`] and
/// [`VisionEncoderDenseBackbone`].
pub trait VisionEncoderDenseBackboneMeta {
    /// The encoder's meta.
    fn encoder_meta(&self) -> &dyn VisionEncoderMeta;

    /// Whether each feature map is taken through the transformer's final
    /// norm.
    fn norm_taps(&self) -> bool;

    /// The image channels.
    fn in_channels(&self) -> usize {
        self.encoder_meta().in_channels()
    }

    /// The feature maps' total stride, `[height, width]`: the image size
    /// over the patch grid's (0 for an empty grid).
    fn stride(&self) -> [usize; 2] {
        let encoder = self.encoder_meta();
        let ([h, w], [gh, gw]) = (encoder.image_size(), encoder.grid());
        [
            h.checked_div(gh).unwrap_or(0),
            w.checked_div(gw).unwrap_or(0),
        ]
    }

    /// The multiple each side of the input must be, `[height, width]`: the
    /// patch stride ([`stride`](Self::stride); a plain patch embedding's
    /// patch size). An encoder whose position table resamples
    /// ([`VisionEncoderMeta::pos_resample`]) runs at any such multiple; one
    /// whose table is fixed, at its own image size alone.
    fn input_multiple(&self) -> [usize; 2] {
        self.stride()
    }

    /// Each feature map's channels and total stride, in order: one per
    /// transformer layer, `d_model` channels at [`stride`](Self::stride).
    fn feature_maps(&self) -> Vec<(usize, [usize; 2])> {
        let encoder = self.encoder_meta();
        vec![(encoder.d_model(), self.stride()); encoder.n_layers()]
    }
}

/// [`VisionEncoderDenseBackbone`] Config: a headless vision encoder, and
/// whether its taps go through its final norm.
///
/// Implements [`VisionEncoderDenseBackboneMeta`].
#[derive(Config, Debug)]
pub struct VisionEncoderDenseBackboneConfig {
    /// The encoder: headless, no head norm, no class-attention tail and no
    /// attention pool (none of them runs in a backbone).
    pub encoder: VisionEncoderStructureConfig,

    /// Whether each feature map is taken through the transformer's final
    /// norm (a decoder stack's; a cross-covariance stack has none).
    pub norm_taps: bool,
}

impl VisionEncoderDenseBackboneMeta for VisionEncoderDenseBackboneConfig {
    fn encoder_meta(&self) -> &dyn VisionEncoderMeta {
        &self.encoder
    }

    fn norm_taps(&self) -> bool {
        self.norm_taps
    }
}

impl VisionEncoderDenseBackboneConfig {
    /// Checks it is valid and only what a dense backbone runs: the encoder
    /// valid; headless (no classes), no head norm, no class-attention tail,
    /// no attention pool; the patch grid tiling the image at a whole
    /// stride; a final norm to take the taps through when
    /// [`norm_taps`](Self::norm_taps).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause; as the encoder's
    /// [`try_validate`](VisionEncoderStructureConfig::try_validate), under an
    /// `encoder` frame.
    pub fn try_validate(&self) -> BunsenResult<()> {
        const OWNER: &str = "VisionEncoderDenseBackboneConfig";
        let encoder = &self.encoder;
        encoder.try_validate().context("encoder")?;
        if encoder.num_classes() != 0 {
            return Err(ConstraintError::custom(
                OWNER,
                "encoder.head",
                format!(
                    "a backbone is headless (num_classes 0), not {}",
                    encoder.num_classes()
                ),
            )
            .into());
        }
        if encoder.head.fc_norm.is_some() {
            return Err(ConstraintError::custom(
                OWNER,
                "encoder.head.fc_norm",
                "a backbone runs no head: no head norm",
            )
            .into());
        }
        if encoder.class_tail.is_some() {
            return Err(ConstraintError::custom(
                OWNER,
                "encoder.class_tail",
                "a backbone taps the transformer's layers: no class-attention tail",
            )
            .into());
        }
        if matches!(encoder.pool, TokenPoolConfig::Map(_)) {
            return Err(ConstraintError::custom(
                OWNER,
                "encoder.pool",
                "a backbone runs no pool: no attention pool",
            )
            .into());
        }
        let (image, grid, stride) = (encoder.image_size(), encoder.grid(), self.stride());
        let tiled = [grid[0] * stride[0], grid[1] * stride[1]];
        if stride.contains(&0) || tiled != image {
            return Err(ConstraintError::new(
                OWNER,
                "encoder",
                Rule::Relation {
                    lhs: (
                        "the patch grid times its stride".into(),
                        format!("{tiled:?}"),
                    ),
                    op: "==",
                    rhs: ("the image size".into(), format!("{image:?}")),
                },
            )
            .into());
        }
        if self.norm_taps && encoder.stack.decoder().is_none() {
            return Err(ConstraintError::custom(
                OWNER,
                "norm_taps",
                "a cross-covariance stack has no final norm to take the taps through",
            )
            .into());
        }
        Ok(())
    }
}

impl ModuleInit<VisionEncoderDenseBackbone> for VisionEncoderDenseBackboneConfig {
    /// Builds the backbone.
    ///
    /// # Errors
    ///
    /// As [`try_validate`](Self::try_validate), and as the encoder's
    /// `try_init`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<VisionEncoderDenseBackbone> {
        self.try_validate()?;
        Ok(VisionEncoderDenseBackbone {
            encoder: self.encoder.try_init(device).context("encoder")?,
            norm_taps: self.norm_taps,
        })
    }
}

/// A vision encoder as a dense backbone: each transformer layer's output as
/// a map over the patch grid, through the transformer's final norm when
/// [`norm_taps`](Self::norm_taps), the prefix tokens (class, distillation,
/// register) left out.
///
/// The encoder runs at its own image size, its position table's grid; when
/// the table resamples ([`VisionEncoderMeta::pos_resample`]), at any
/// multiple of the patch size, the maps over the images' grid
/// ([`input_grid`](VisionEncoderModel::input_grid)).
///
/// Built by [`VisionEncoderDenseBackboneConfig`].
/// Implements [`VisionEncoderDenseBackboneMeta`].
///
/// ## Discussion
///
/// With [`norm_taps`](Self::norm_taps), its maps are `DINOv2`'s
/// `get_intermediate_layers(norm=True)` and `transformers`' `Dinov2Backbone`
/// (`apply_layernorm`), the class token dropped: DPT's "ignore" readout.
/// Without, they are timm's `forward_intermediates`
/// ([`layer_maps`](VisionEncoderModel::layer_maps)).
#[derive(Module, Debug)]
pub struct VisionEncoderDenseBackbone {
    /// The encoder; its pool and head do not run.
    pub encoder: VisionEncoderModel,

    /// Whether each feature map is taken through the transformer's final
    /// norm.
    #[module(skip)]
    pub norm_taps: bool,
}

impl VisionEncoderDenseBackboneMeta for VisionEncoderDenseBackbone {
    fn encoder_meta(&self) -> &dyn VisionEncoderMeta {
        &self.encoder
    }

    fn norm_taps(&self) -> bool {
        self.norm_taps
    }
}

impl InputDTypes for VisionEncoderDenseBackbone {
    /// The dtype its parameters were loaded in (its patch embedding's), and
    /// so the one it computes in; f32 for one with none.
    fn preferred_dtype(&self) -> FloatDType {
        module_float_dtype(&self.encoder.patch_embed).unwrap_or(FloatDType::F32)
    }
}

/// [`feature_maps_of`](VisionEncoderDenseBackbone::feature_maps_of) casts its
/// images to the backbone's dtype.
impl CoercesInput for VisionEncoderDenseBackbone {}

impl VisionEncoderDenseBackbone {
    /// The feature maps: each transformer layer's output, through the
    /// final norm when [`norm_taps`](Self::norm_taps), its patch tokens as a
    /// map.
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, in_channels, height, width]` at a size the encoder
    ///   takes ([`input_grid`](VisionEncoderModel::input_grid)), in any float
    ///   dtype: cast to the backbone's.
    ///
    /// # Returns
    ///
    /// `n_layers` maps, `[batch, d_model, grid_h, grid_w]` each, over the
    /// images' grid.
    ///
    /// # Panics
    ///
    /// With [`norm_taps`](Self::norm_taps) on a stack without a final norm
    /// (a cross-covariance stack), which the config refuses; as
    /// [`input_grid`](VisionEncoderModel::input_grid).
    pub fn feature_maps_of(
        &self,
        images: Tensor<4>,
    ) -> Vec<Tensor<4>> {
        let encoder = &self.encoder;
        let norm = self.norm_taps.then(|| {
            encoder
                .stack
                .final_norm()
                .expect("norm_taps on a stack with a final norm")
        });
        let [_, _, height, width] = images.dims();
        let grid = encoder.input_grid([height, width]);
        encoder
            .stack
            .layer_outputs(encoder.embed(self.coerce_input(images)), grid)
            .into_iter()
            .map(|tokens| {
                let tokens = match norm {
                    Some(norm) => norm.forward(tokens),
                    None => tokens,
                };
                encoder.grid_map(tokens, grid)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use burn::tensor::{
        Distribution,
        s,
    };
    use num_rational::Ratio;
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            activation::BunsenActivationConfig,
            images::{
                heads::{
                    PyramidTowerHeadConfig,
                    PyramidTowerSetConfig,
                },
                models::{
                    conv_net::{
                        ConvLayersConfig,
                        ConvNetContractConfig,
                        ConvStemContractConfig,
                        ConvStemPoolKind,
                    },
                    dense_prediction::{
                        DenseBackbone,
                        DenseBackboneConfig,
                        DenseHeadConfig,
                        DensePredictionMeta,
                        DensePredictionModel,
                        testing::{
                            toy_conv,
                            toy_vision_encoder,
                            toy_vision_encoder_dense_structure,
                        },
                    },
                },
                patching::{
                    patch_embed::PatchEmbedConfig,
                    prefix_tokens::PrefixTokensConfig,
                },
            },
            mlp::BunsenMlpConfig,
            norm::{
                BunsenLayerNormConfig,
                BunsenNormalizationConfig,
            },
            pooling::LatentAttentionPoolConfig,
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
                    VisionBackboneConfig,
                },
            },
        },
        burner::module::ToStructureConfig,
        errors::testing::ErrorMatcher,
        support::testing::{
            IDENTICAL,
            ROUNDING,
            assert_meta,
            assert_tensors_close,
            cpu_device,
            expect_variant,
            seeded_tensor,
        },
    };

    /// The toy encoder's 2 prefix tokens (class, one register) before its
    /// 4x4 grid of 8-wide tokens.
    const PREFIX: usize = 2;

    /// The patch tokens of `[batch, PREFIX + 16, 8]` tokens as a
    /// `[batch, 8, 4, 4]` map, the prefix dropped.
    fn patch_map(tokens: Tensor<3>) -> Tensor<4> {
        let batch = tokens.dims()[0];
        tokens
            .slice(s![.., PREFIX..])
            .reshape([batch, 4, 4, 8])
            .permute([0, 3, 1, 2])
    }

    /// One tower set over levels of `channels`, `1x1` to 3 channels.
    fn towers(channels: &[usize]) -> Vec<DenseHeadConfig> {
        vec![DenseHeadConfig::Towers(PyramidTowerHeadConfig::new(
            channels.to_vec(),
            vec![PyramidTowerSetConfig::new(
                "depth".to_string(),
                channels.iter().map(|&c| toy_conv([c, 3], 1, 1)).collect(),
            )],
        ))]
    }

    /// The backbone's meta: one map per layer, `d_model` channels at the
    /// patch size; the config's and the module's agree.
    #[test]
    fn test_meta() {
        let config = VisionEncoderDenseBackboneConfig::new(toy_vision_encoder(), true);
        let model: VisionEncoderDenseBackbone = config.init(&cpu_device());
        assert_meta!([config, model] => {
            in_channels: 3,
            norm_taps: true,
            stride: [4, 4],
            input_multiple: [4, 4],
            feature_maps: vec![(8, [4, 4]); 3],
        });
    }

    /// Each tap is the layer's output through the final norm, the prefix
    /// tokens dropped: the last is the encoder's output tokens' patch grid;
    /// without `norm_taps`, the encoder's layer maps.
    #[test]
    #[serial]
    fn test_taps_through_the_final_norm() {
        let device = cpu_device();
        let config = VisionEncoderDenseBackboneConfig::new(toy_vision_encoder(), true);
        let model: VisionEncoderDenseBackbone = config.init(&device);
        let images = seeded_tensor::<4>(7, [2, 3, 16, 16], Distribution::Default, &device);
        let maps = model.feature_maps_of(images.clone());
        assert_eq!(maps.len(), 3);

        let encoder = &model.encoder;
        let stack = encoder.stack.decoder().expect("a decoder stack");
        let (_, layers) = stack.encoder_forward_layers(encoder.embed(images.clone()), None);
        for (map, layer) in maps.iter().zip(layers) {
            assert_eq!(map.dims(), [2, 8, 4, 4]);
            let expected = patch_map(stack.norm.forward(layer));
            assert_tensors_close(map, &expected, IDENTICAL);
        }
        let output = patch_map(encoder.feature_tokens(images.clone()));
        assert_tensors_close(&maps[2], &output, ROUNDING);

        let raw = VisionEncoderDenseBackbone {
            norm_taps: false,
            ..model
        };
        for (map, expected) in raw
            .feature_maps_of(images.clone())
            .iter()
            .zip(raw.encoder.layer_maps(images))
        {
            assert_tensors_close(map, &expected, IDENTICAL);
        }
    }

    /// A dense model over the backbone: its taps are the backbone's maps at
    /// the tapped layers, every level at the patch size, and each head map at
    /// the grid's size.
    #[test]
    #[serial]
    fn test_dense_model_over_the_backbone() {
        let device = cpu_device();
        let config = toy_vision_encoder_dense_structure(towers(&[6, 8]));
        let model: DensePredictionModel = config.init(&device);
        assert_meta!([config, model] => {
            in_channels: 3,
            input_multiple: [4, 4],
            taps: vec![0, 2],
            backbone_maps: vec![(8, [4, 4]); 3],
        });
        for meta in [&config as &dyn DensePredictionMeta, &model] {
            let stride = [4, 4].map(Ratio::from);
            assert_eq!(meta.try_level_strides().unwrap(), vec![stride; 2]);
            assert_eq!(meta.try_set_strides().unwrap(), vec![vec![stride; 2]]);
        }

        let images = seeded_tensor::<4>(9, [2, 3, 16, 16], Distribution::Default, &device);
        expect_variant!(
            let DenseBackbone::VisionEncoder(backbone) = &model.backbone,
            "a vision encoder backbone",
        );
        let maps = backbone.feature_maps_of(images.clone());
        let taps = model.forward_taps(images.clone());
        assert_eq!(taps.len(), 2);
        assert_tensors_close(&taps[0], &maps[0], IDENTICAL);
        assert_tensors_close(&taps[1], &maps[2], IDENTICAL);
        let out = model.forward(images);
        assert_eq!(out.len(), 1);
        for map in &out[0] {
            assert_eq!(map.dims(), [2, 3, 4, 4]);
        }
    }

    /// A layer norm of 8 features, epsilon `1e-6`.
    fn norm() -> BunsenNormalizationConfig {
        BunsenNormalizationConfig::Layer(BunsenLayerNormConfig::new(8).with_epsilon(1e-6))
    }

    /// A `GELU` MLP over 8 features, 4x wide.
    fn mlp() -> BunsenMlpConfig {
        BunsenMlpConfig::expansion(8, 4)
            .with_act(BunsenActivationConfig::Gelu)
            .with_bias(true)
    }

    /// The toy encoder with no prefix tokens and an average pool, its
    /// transformer three cross-covariance blocks over the 4x4 grid.
    fn cross_covariance(backbone: &mut VisionEncoderDenseBackboneConfig) {
        let encoder = &mut backbone.encoder;
        encoder.tokens = PrefixTokensConfig::new(8, 16).with_class_token(false);
        encoder.pool = TokenPoolConfig::Avg;
        encoder.stack = CrossCovarianceStackConfig::uniform(
            3,
            CrossCovarianceBlockConfig::new(
                CrossCovarianceAttentionConfig::new(8, 2),
                LocalPatchInteractionConfig::new(8),
                mlp().into(),
                norm(),
            ),
        )
        .into();
    }

    /// A head, a head norm, a class-attention tail, an attention pool, a
    /// grid that does not tile the image, or `norm_taps` on a
    /// cross-covariance stack are `Constraint`, under the dense model's
    /// `backbone` frame; and so is an invalid encoder, under an `encoder`
    /// frame.
    #[test]
    fn test_illegal() {
        const OWNER: &str = "VisionEncoderDenseBackboneConfig";
        let with = |f: fn(&mut VisionEncoderDenseBackboneConfig)| {
            let mut config = toy_vision_encoder_dense_structure(towers(&[6, 8]));
            expect_variant!(
                let DenseBackboneConfig::VisionEncoder(backbone) = &mut config.backbone,
                "a vision encoder backbone",
            );
            f(backbone);
            config.try_validate()
        };
        with(|_| ()).unwrap();
        ErrorMatcher::constraint()
            .constraint_on(OWNER, "encoder.head")
            .frame_contains("backbone")
            .assert_err(&with(|b| b.encoder.head.num_classes = 5));
        ErrorMatcher::constraint()
            .constraint_on(OWNER, "encoder.head.fc_norm")
            .assert_err(&with(|b| b.encoder.head.fc_norm = Some(norm())));
        ErrorMatcher::constraint()
            .constraint_on(OWNER, "encoder.class_tail")
            .assert_err(&with(|b| {
                b.encoder.tokens = PrefixTokensConfig::new(8, 16).with_class_token(false);
                b.encoder.class_tail = Some(ClassAttentionTailConfig::new(
                    vec![ClassAttentionBlockConfig::new(
                        ClassAttentionConfig::new(8, 2),
                        mlp().into(),
                        norm(),
                    )],
                    norm(),
                ));
            }));
        ErrorMatcher::constraint()
            .constraint_on(OWNER, "encoder.pool")
            .assert_err(&with(|b| {
                b.encoder.pool = TokenPoolConfig::Map(LatentAttentionPoolConfig::new(
                    8,
                    2,
                    BunsenMlpConfig::new(8, 32, 8),
                    norm(),
                ))
            }));
        ErrorMatcher::constraint()
            .constraint_on(OWNER, "encoder")
            .message_contains(
                "the patch grid times its stride ([28, 32]) must be == the image size",
            )
            .assert_err(&with(|b| {
                // A SAME-padded stem at stride 4 maps 30x32 images to 8x8, cut
                // in 2x2 patches: a 4x4 grid at no whole stride of 30.
                let net = ConvNetContractConfig::new(
                    ConvStemContractConfig::new(vec![6]).with_pool(ConvStemPoolKind::SameMax),
                    vec![],
                    0,
                )
                .with_layers(ConvLayersConfig::new().with_same_pad(true))
                .to_structure();
                b.encoder.patch_embed = PatchEmbedConfig::new([8, 8], 2, 6, 8).into();
                b.encoder.backbone = Some(VisionBackboneConfig::new(net, [30, 32]));
            }));
        with(|b| {
            cross_covariance(b);
            b.norm_taps = false;
        })
        .unwrap();
        ErrorMatcher::constraint()
            .constraint_on(OWNER, "norm_taps")
            .assert_err(&with(cross_covariance));
        ErrorMatcher::constraint()
            .frame_contains("encoder")
            .assert_err(&with(|b| b.encoder.tokens.d_model = 6));
    }
}
