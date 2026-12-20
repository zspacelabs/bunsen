use burn::{
    Tensor,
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
        images::{
            models::{
                classifier_head::ClassifierHeadConfig,
                conv_net::{
                    ConvLayersConfig,
                    ConvNetContractConfig,
                    ConvStemContractConfig,
                    ConvStemPoolKind,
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
                csa::{
                    AttentionMask,
                    CausalSelfAttentionConfig,
                },
            },
            decoders::{
                causal::CausalDecoderBlockConfig,
                stack::UniformStackConfig,
            },
            embedding::RotaryEmbeddingConfig,
            encoders::cross_covariance::{
                CrossCovarianceBlockConfig,
                CrossCovarianceStackConfig,
                LocalPatchInteractionConfig,
            },
            models::vision_encoder::TokenPoolConfig,
        },
    },
    burner::module::{
        ModuleInit,
        ToStructureConfig,
    },
    errors::testing::ErrorMatcher,
    support::testing::{
        IDENTICAL,
        ROUNDING,
        assert_meta,
        assert_tensors_close,
        cpu_device,
        seeded_tensor,
    },
};

/// A layer norm of `d` features, epsilon `1e-6`.
fn norm(d: usize) -> BunsenNormalizationConfig {
    BunsenNormalizationConfig::Layer(BunsenLayerNormConfig::new(d).with_epsilon(1e-6))
}

/// A tiny vision encoder: 16x16 images in 4x4 patches (a 4x4 grid), 8 wide, two
/// layers of two heads, `reg` register tokens, and 5 classes.
fn tiny(
    pool: TokenPoolKind,
    reg: usize,
) -> VisionEncoderStructureConfig {
    let d = 8;
    let fc_norm = pool.timm_fc_norm();
    let tokens = PrefixTokensConfig::new(d, 16).with_reg_tokens(reg);
    let stack = UniformStackConfig::new(
        2,
        CausalDecoderBlockConfig::new(
            CausalSelfAttentionConfig::new(2, 2, d)
                .with_norm(None)
                .with_qkv_bias(true)
                .with_output_bias(true)
                .with_mask(AttentionMask::Bidirectional)
                .into(),
            BunsenMlpConfig::expansion(d, 4)
                .with_act(BunsenActivationConfig::Gelu)
                .with_bias(true)
                .into(),
        )
        .with_norm(norm(d)),
        match fc_norm {
            true => BunsenNormalizationConfig::Identity,
            false => norm(d),
        },
        RotaryEmbeddingConfig::unrotated(4),
    )
    .to_structure();
    VisionEncoderStructureConfig::new(
        PatchEmbedConfig::new([16, 16], 4, 3, d).into(),
        tokens,
        stack.into(),
        ClassifierHeadConfig::new(d, 5).with_fc_norm(fc_norm.then(|| norm(d))),
    )
    .with_pool(TokenPoolConfig::try_from_kind(pool).unwrap())
}

/// [`tiny`] with a class-attention tail of two `update` blocks after the
/// transformer: no prefix tokens before it, and the stack's final norm the
/// tail's.
fn tiny_tail(update: ClassAttentionUpdate) -> VisionEncoderStructureConfig {
    let d = 8;
    let mut config = tiny(TokenPoolKind::Token, 0);
    config.tokens = PrefixTokensConfig::new(d, 16).with_class_token(false);
    config.stack.decoder_mut().unwrap().norm = BunsenNormalizationConfig::Identity;
    let block = ClassAttentionBlockConfig::new(
        ClassAttentionConfig::new(d, 2),
        BunsenMlpConfig::expansion(d, 4)
            .with_act(BunsenActivationConfig::Gelu)
            .with_bias(true)
            .into(),
        norm(d),
    )
    .with_update(update);
    config.with_class_tail(Some(ClassAttentionTailConfig::new(
        vec![block.clone(), block],
        norm(d),
    )))
}

/// A class-attention tail's class token leads the output tokens: one prefix
/// token there, none in the transformer's; the layer maps are the
/// transformer's, and the grid map takes either.
#[test]
#[serial]
fn test_class_tail() {
    let device = cpu_device();
    for update in [
        ClassAttentionUpdate::ClassOnly,
        ClassAttentionUpdate::AllTokens { tokens_norm: true },
    ] {
        let config = tiny_tail(update);
        let model: VisionEncoderModel = config.init(&device);
        assert_meta!([config, model] agree => n_prefix, d_model, num_classes);
        assert_eq!(model.n_prefix(), 1);
        let images: Tensor<4> = seeded_tensor(3, [2, 3, 16, 16], Distribution::Default, &device);
        assert_eq!(model.forward(images.clone()).dims(), [2, 5]);
        let tokens = model.feature_tokens(images.clone());
        assert_eq!(tokens.dims(), [2, 1 + 16, 8]);
        assert_eq!(model.grid_map(tokens, [4, 4]).dims(), [2, 8, 4, 4]);
        let maps = model.layer_maps(images);
        assert_eq!(maps.len(), 2);
        assert_eq!(maps[1].dims(), [2, 8, 4, 4]);
    }
}

/// A tail of no blocks, or of blocks of two widths, is `Constraint`.
#[test]
fn test_class_tail_refusals() {
    let device = cpu_device();
    let mut tail = tiny_tail(ClassAttentionUpdate::ClassOnly)
        .class_tail
        .unwrap();
    let mut empty = tail.clone();
    empty.layers.clear();
    ErrorMatcher::constraint()
        .message_contains("layers")
        .assert_err(&ModuleInit::<ClassAttentionTail>::try_init(&empty, &device));
    tail.layers[1].attn.d_model = 6;
    tail.layers[1].mlp = BunsenMlpConfig::expansion(6, 4).into();
    ErrorMatcher::constraint()
        .message_contains("a block's d_model (6) must be == the first's (8)")
        .assert_err(&ModuleInit::<ClassAttentionTail>::try_init(&tail, &device));
}

/// [`tiny_tail`] of `XCiT`'s `tokens_norm` blocks, its transformer a
/// cross-covariance stack of two blocks over the 4x4 grid.
fn tiny_cross_covariance() -> VisionEncoderStructureConfig {
    let d = 8;
    let mut config = tiny_tail(ClassAttentionUpdate::AllTokens { tokens_norm: true });
    config.stack = CrossCovarianceStackConfig::uniform(
        2,
        CrossCovarianceBlockConfig::new(
            CrossCovarianceAttentionConfig::new(d, 2),
            LocalPatchInteractionConfig::new(d),
            BunsenMlpConfig::expansion(d, 4)
                .with_act(BunsenActivationConfig::Gelu)
                .with_bias(true)
                .into(),
            norm(d),
        ),
    )
    .into();
    config
}

/// A cross-covariance stack runs over the patch grid: the class token is
/// the tail's, the layer maps are its blocks', and its names are its own
/// under `stack.`. Prefix tokens before it are `Constraint`.
#[test]
#[serial]
fn test_cross_covariance_stack() {
    let device = cpu_device();
    let config = tiny_cross_covariance();
    let model: VisionEncoderModel = config.init(&device);
    assert_meta!([config, model] agree => n_prefix, d_model, n_layers, num_classes);
    assert!(model.stack.decoder().is_none());
    let images: Tensor<4> = seeded_tensor(3, [2, 3, 16, 16], Distribution::Default, &device);
    assert_eq!(model.forward(images.clone()).dims(), [2, 5]);
    assert_eq!(model.feature_tokens(images.clone()).dims(), [2, 1 + 16, 8]);
    let maps = model.layer_maps(images);
    assert_eq!(maps.len(), 2);
    assert_eq!(maps[1].dims(), [2, 8, 4, 4]);
    #[cfg(feature = "store")]
    {
        use burn::store::ModuleSnapshot;
        // As a load sees them: the enums' variants are not in the paths.
        let names: Vec<String> = model
            .collect(None, None, true)
            .into_iter()
            .map(|t| t.name)
            .collect();
        for name in [
            "stack.layers.0.attn.branch.temperature",
            "stack.layers.1.local.branch.conv1.weight",
            "stack.layers.1.local.scale",
        ] {
            assert!(names.iter().any(|n| n == name), "{name} in {names:?}");
        }
    }

    let mut prefixed = tiny_cross_covariance().with_class_tail(None);
    prefixed.tokens = prefixed.tokens.with_class_token(true);
    ErrorMatcher::constraint()
        .message_contains("a cross-covariance stack runs over the patch grid alone")
        .assert_err(&ModuleInit::<VisionEncoderModel>::try_init(
            &prefixed, &device,
        ));
}

/// The steps' shapes, and the meta of the config and the model agree.
#[test]
#[serial]
fn test_shapes_and_meta() {
    let device = cpu_device();
    for (pool, reg) in [(TokenPoolKind::Token, 0), (TokenPoolKind::Avg, 2)] {
        let config = tiny(pool, reg);
        let model: VisionEncoderModel = config.init(&device);
        assert_meta!([config, model] agree =>
            in_channels,
            patch_size,
            d_model,
            n_layers,
            n_prefix,
            num_classes,
        );
        assert_eq!(model.grid(), [4, 4]);
        assert_eq!(model.image_size(), [16, 16]);
        let images: Tensor<4> = seeded_tensor(1, [2, 3, 16, 16], Distribution::Default, &device);
        assert_eq!(model.forward(images.clone()).dims(), [2, 5]);
        assert_eq!(
            model.feature_tokens(images.clone()).dims(),
            [2, 1 + reg + 16, 8]
        );
        assert_eq!(model.pooled_features(images.clone()).dims(), [2, 8]);
        let maps = model.layer_maps(images);
        assert_eq!(maps.len(), 2);
        assert_eq!(maps[1].dims(), [2, 8, 4, 4]);
    }
}

/// The last layer's map, normed, is the feature tokens' grid; the logits
/// are the head over the pooled features.
#[test]
#[serial]
fn test_steps_compose() {
    let device = cpu_device();
    let model: VisionEncoderModel = tiny(TokenPoolKind::Token, 1).init(&device);
    let images: Tensor<4> = seeded_tensor(2, [2, 3, 16, 16], Distribution::Default, &device);
    let tolerance = Tolerance::rel_abs(1e-5, 1e-5);
    let states = model
        .stack
        .layer_outputs(model.embed(images.clone()), model.grid());
    let tokens = model.feature_tokens(images.clone());
    assert_tensors_close(
        &model.grid_map(
            model
                .stack
                .decoder()
                .unwrap()
                .norm
                .forward(states[1].clone()),
            model.grid(),
        ),
        &model.grid_map(tokens.clone(), model.grid()),
        tolerance,
    );
    assert_tensors_close(
        &model
            .head
            .fc
            .as_ref()
            .unwrap()
            .forward(model.pooled_features(images.clone())),
        &model.forward(images),
        tolerance,
    );
}

/// A headless model's output is its pooled features; re-heading builds a
/// classifier.
#[test]
#[serial]
fn test_headless_and_with_classes() {
    let device = cpu_device();
    let mut config = tiny(TokenPoolKind::Token, 0);
    config.head.num_classes = 0;
    let model: VisionEncoderModel = config.init(&device);
    assert_eq!(model.num_classes(), 0);
    let images: Tensor<4> = seeded_tensor(3, [1, 3, 16, 16], Distribution::Default, &device);
    assert_tensors_close(
        &model.forward(images.clone()),
        &model.pooled_features(images.clone()),
        IDENTICAL,
    );
    let model = model.with_classes(7);
    assert_eq!(model.forward(images).dims(), [1, 7]);
}

/// The parts must agree.
#[test]
fn test_disagreeing_parts_are_illegal() {
    let device = cpu_device();
    let illegal = |config: VisionEncoderStructureConfig, message: &str| {
        ErrorMatcher::constraint()
            .message_contains(message)
            .assert_err(&ModuleInit::<VisionEncoderModel>::try_init(
                &config, &device,
            ));
    };
    let mut config = tiny(TokenPoolKind::Token, 0);
    config.tokens.d_model = 6;
    illegal(
        config,
        "tokens: d_model (6) must be == the stack's d_model (8)",
    );
    let mut config = tiny(TokenPoolKind::Token, 0);
    config.tokens.n_patches = 9;
    illegal(
        config,
        "tokens.n_patches (9) must be == the patch grid's patches (16)",
    );
    let mut config = tiny(TokenPoolKind::Token, 0);
    config.pool = TokenPoolConfig::Distilled;
    illegal(config, "prefix reads (2) must be <= n_prefix (1)");
    let mut config = tiny(TokenPoolKind::Token, 0);
    config.head.distilled = true;
    illegal(config, "a Token pool with a head that is distilled");
    let mut config = tiny(TokenPoolKind::Token, 0);
    config.patch_embed = PatchEmbedConfig::new([18, 16], 4, 3, 8).into();
    illegal(
        config,
        "input_resolution: 18 is not a multiple of patch_size (4)",
    );

    let latent =
        |d: usize| LatentAttentionPoolConfig::new(d, 2, BunsenMlpConfig::new(d, 4 * d, d), norm(d));
    let mut config = tiny(TokenPoolKind::Token, 0);
    config.pool = TokenPoolConfig::Map(latent(6));
    illegal(
        config,
        "pool: the attention's d_model (6) must be == the stack's d_model (8)",
    );

    let mut config = tiny_tail(ClassAttentionUpdate::ClassOnly);
    config.tokens = PrefixTokensConfig::new(8, 16);
    illegal(
        config,
        "a class-attention tail brings the class token, after the transformer: the prefix \
         tokens have 1, and must have none",
    );
    let mut config = tiny_tail(ClassAttentionUpdate::ClassOnly);
    for layer in &mut config.class_tail.as_mut().unwrap().layers {
        layer.attn.d_model = 6;
        layer.mlp = BunsenMlpConfig::expansion(6, 4).into();
    }
    illegal(
        config,
        "class_tail: d_model (6) must be == the stack's d_model (8)",
    );
}

/// A [`Map`](TokenPoolKind::Map) pool attends over the patch tokens: its
/// pool is one vector per image, the model's width.
#[test]
#[serial]
fn test_map_pool() {
    let device = cpu_device();
    let mut config = tiny(TokenPoolKind::Token, 0);
    config.pool = TokenPoolConfig::Map(LatentAttentionPoolConfig::new(
        8,
        2,
        BunsenMlpConfig::new(8, 32, 8),
        norm(8),
    ));
    let model: VisionEncoderModel = config.init(&device);
    assert!(model.pool.latent.is_some());
    let images = seeded_tensor::<4>(101, [2, 3, 16, 16], Distribution::Default, &device);
    assert_eq!(model.pooled_features(images.clone()).dims(), [2, 8]);
    assert_eq!(model.forward(images).dims(), [2, 5]);
}

/// A hybrid: a conv backbone (a SAME-padded stem alone, stride 4) whose
/// 6-channel map the patch embedding cuts, in 2x2 patches. The model takes
/// the backbone's images; a map that is not the patch embedding's input is
/// refused, as is a backbone with a head.
#[test]
#[serial]
fn test_backbone() {
    let net = |classes: usize| {
        ConvNetContractConfig::new(
            ConvStemContractConfig::new(vec![6]).with_pool(ConvStemPoolKind::SameMax),
            vec![],
            classes,
        )
        .with_layers(ConvLayersConfig::new().with_same_pad(true))
        .to_structure()
    };
    let mut config = tiny(TokenPoolKind::Token, 0);
    config.patch_embed = PatchEmbedConfig::new([8, 8], 2, 6, 8).into();
    config.backbone = Some(VisionBackboneConfig::new(net(0), [30, 32]));
    assert_eq!(config.in_channels(), 3);
    assert_eq!(config.image_size(), [30, 32]);
    assert_eq!(config.grid(), [4, 4]);
    let device = cpu_device();
    let model: VisionEncoderModel = config.init(&device);
    assert_eq!(model.image_size(), [30, 32]);
    assert_eq!(model.in_channels(), 3);
    let images: Tensor<4> = seeded_tensor(3, [2, 3, 30, 32], Distribution::Default, &device);
    assert_eq!(model.forward(images.clone()).dims(), [2, 5]);
    // The backbone's map is the patch embedding's input.
    let backbone = model.backbone.as_ref().unwrap();
    let tokens = model.patch_embed.forward(backbone.forward(images.clone()));
    assert_tensors_close(
        &model.embed(images),
        &model.tokens.forward(tokens),
        ROUNDING,
    );

    let illegal = |config: VisionEncoderStructureConfig, message: &str| {
        let built: crate::errors::BunsenResult<VisionEncoderModel> = config.try_init(&device);
        ErrorMatcher::constraint()
            .message_contains(message)
            .assert_err(&built);
    };
    let mut wrong_size = config.clone();
    wrong_size.backbone = Some(VisionBackboneConfig::new(net(0), [16, 16]));
    illegal(
        wrong_size,
        "the backbone's map (6 channels at [4, 4]) must be == the patch embedding's input (6 channels at [8, 8])",
    );
    let mut headed = config;
    headed.backbone = Some(VisionBackboneConfig::new(net(5), [30, 32]));
    illegal(headed, "the backbone has a head of 5 classes");
}

/// A model whose position table resamples runs at another multiple of its
/// patch size: on 16x24 images (a 4x6 grid) it is its twin built at that
/// size, whose fixed table is the 4x4 table resampled to 4x6 by the rule;
/// its pool, logits and layer maps run over the images' grid.
#[test]
#[serial]
fn test_any_size_is_a_twin_with_the_resampled_table() {
    use burn::module::Param;

    use crate::blocks::images::patching::pos_embed_resample::PosEmbedResample;

    let device = cpu_device();
    for (rule, reg) in [
        (PosEmbedResample::ToSize, 0),
        (PosEmbedResample::ScaleOffset { offset: 0.1 }, 1),
    ] {
        let mut config = tiny(TokenPoolKind::Token, reg);
        config.tokens.pos_resample = rule;
        let model: VisionEncoderModel = config.init(&device);
        assert_meta!([config, model] agree => pos_resample);
        assert_eq!(model.input_grid([16, 24]), [4, 6]);
        assert_eq!(model.input_grid([16, 16]), [4, 4]);

        let mut twin = model.clone();
        let VisionPatchEmbed::Patches(patches) = &mut twin.patch_embed else {
            panic!("a patch conv");
        };
        patches.input_resolution = [16, 24];
        twin.tokens.pos_embed = model
            .tokens
            .pos_embed_at([4, 4], [4, 6])
            .map(Param::from_tensor);
        twin.tokens.n_patches = 24;
        twin.tokens.pos_resample = PosEmbedResample::Fixed;
        assert_eq!(twin.grid(), [4, 6]);

        let images: Tensor<4> = seeded_tensor(4, [2, 3, 16, 24], Distribution::Default, &device);
        let tokens = model.feature_tokens(images.clone());
        assert_eq!(tokens.dims(), [2, 1 + reg + 24, 8]);
        assert_tensors_close(&tokens, &twin.feature_tokens(images.clone()), ROUNDING);
        assert_tensors_close(
            &model.forward(images.clone()),
            &twin.forward(images.clone()),
            ROUNDING,
        );
        let maps = model.layer_maps(images.clone());
        assert_eq!(maps[1].dims(), [2, 8, 4, 6]);
        assert_tensors_close(&maps[1], &twin.layer_maps(images)[1], ROUNDING);
    }
}

/// A model whose table does not resample takes its own size alone.
#[test]
#[serial]
#[should_panic(expected = "the model runs at its own size, [16, 16]")]
fn test_a_fixed_table_refuses_another_size() {
    let device = cpu_device();
    let model: VisionEncoderModel = tiny(TokenPoolKind::Token, 0).init(&device);
    let _ = model.feature_tokens(Tensor::zeros([1, 3, 16, 24], &device));
}

/// A resampling table takes sides that are multiples of the patch size.
#[test]
#[serial]
#[should_panic(expected = "each side must be a positive multiple of the patch size, 4")]
fn test_any_size_refuses_a_partial_patch() {
    use crate::blocks::images::patching::pos_embed_resample::PosEmbedResample;

    let device = cpu_device();
    let mut config = tiny(TokenPoolKind::Token, 0);
    config.tokens.pos_resample = PosEmbedResample::ToSize;
    let model: VisionEncoderModel = config.init(&device);
    let _ = model.feature_tokens(Tensor::zeros([1, 3, 16, 22], &device));
}

/// A resampling table under a conv backbone is `Constraint`: the grid of
/// another size is a strided patch conv's over the images.
#[test]
fn test_any_size_refuses_a_backbone() {
    use crate::blocks::images::patching::pos_embed_resample::PosEmbedResample;

    let mut config = tiny(TokenPoolKind::Token, 0);
    config.patch_embed = PatchEmbedConfig::new([8, 8], 2, 6, 8).into();
    config.backbone = Some(VisionBackboneConfig::new(
        ConvNetContractConfig::new(
            ConvStemContractConfig::new(vec![6]).with_pool(ConvStemPoolKind::SameMax),
            vec![],
            0,
        )
        .with_layers(ConvLayersConfig::new().with_same_pad(true))
        .to_structure(),
        [30, 32],
    ));
    config.tokens.pos_resample = PosEmbedResample::ToSize;
    ErrorMatcher::constraint()
        .constraint_on("VisionEncoderStructureConfig", "backbone")
        .message_contains("a resampled position table")
        .assert_err(&config.try_validate());
}
