use super::*;
use crate::{
    blocks::{
        images::patching::pos_embed_resample::PosEmbedResample,
        norm::BunsenNormalizationConfig,
    },
    burner::module::{
        ToStructureConfig,
        testing::assert_rekeys,
    },
    errors::testing::ErrorMatcher,
    kits::images::depth::depth_anything::DepthAnythingOutput,
    support::testing::expect_variant,
};

/// `depth-anything/Depth-Anything-V2-Small-hf`'s `config.json`, as the Hub
/// serves it (its unread fields kept): the backbone section leaves the
/// layers, the MLP ratio, the norm epsilon and the activation to
/// `Dinov2Config`'s defaults, and the head type to `DepthAnythingConfig`'s.
const SMALL: &str = r#"{
  "_commit_hash": null,
  "architectures": ["DepthAnythingForDepthEstimation"],
  "backbone": null,
  "backbone_config": {
    "architectures": ["Dinov2Model"],
    "hidden_size": 384,
    "image_size": 518,
    "model_type": "dinov2",
    "num_attention_heads": 6,
    "out_features": ["stage3", "stage6", "stage9", "stage12"],
    "out_indices": [3, 6, 9, 12],
    "patch_size": 14,
    "reshape_hidden_states": false,
    "torch_dtype": "float32"
  },
  "fusion_hidden_size": 64,
  "head_hidden_size": 32,
  "head_in_index": -1,
  "initializer_range": 0.02,
  "model_type": "depth_anything",
  "neck_hidden_sizes": [48, 96, 192, 384],
  "patch_size": 14,
  "reassemble_factors": [4, 2, 1, 0.5],
  "reassemble_hidden_size": 384,
  "torch_dtype": "float32",
  "transformers_version": null,
  "use_pretrained_backbone": false
}"#;

/// The small model's config: `DINOv2-S` tapped at layers 2, 5, 8 and 11,
/// relative, normed taps, its table resampled to the size.
#[test]
fn test_small_config() {
    let config = depth_anything_config_from_str(SMALL).unwrap();
    let encoder = &config.encoder;
    assert_eq!(
        (
            encoder.image_size,
            encoder.patch_size,
            encoder.embed_dim,
            encoder.depth,
            encoder.num_heads,
            encoder.num_classes,
        ),
        (518, 14, 384, 12, 6, 0)
    );
    assert_eq!(encoder.mlp_hidden(), 1536);
    assert!(encoder.layer_scale && encoder.qkv_bias && encoder.class_token);
    expect_variant!(
        let BunsenNormalizationConfig::Layer(norm) = &encoder.norm,
        "a layer norm",
    );
    assert_eq!(norm.epsilon, 1e-6);
    assert_eq!(config.taps, vec![2, 5, 8, 11]);
    assert_eq!(config.neck_hidden_sizes, vec![48, 96, 192, 384]);
    assert_eq!(config.reassemble_factors, vec![4.0, 2.0, 1.0, 0.5]);
    assert_eq!(
        (config.fusion_hidden_size, config.head_hidden_size),
        (64, 32)
    );
    assert!(config.norm_taps);
    assert_eq!(config.pos_resample, PosEmbedResample::ToSize);
    assert_eq!(config.output, DepthAnythingOutput::Relative);
}

/// The large model's backbone states its 24 layers and its taps by
/// `out_indices` `[5, 12, 18, 24]`; without `out_indices`, `out_features`
/// name the stages.
#[test]
fn test_taps() {
    let large = SMALL
        .replace(
            "\"hidden_size\": 384",
            "\"hidden_size\": 1024, \"num_hidden_layers\": 24",
        )
        .replace("[3, 6, 9, 12]", "[5, 12, 18, 24]")
        .replace(
            "\"reassemble_hidden_size\": 384",
            "\"reassemble_hidden_size\": 1024",
        );
    let config = depth_anything_config_from_str(&large).unwrap();
    assert_eq!((config.encoder.embed_dim, config.encoder.depth), (1024, 24));
    assert_eq!(config.taps, vec![4, 11, 17, 23]);

    let named = SMALL.replace("\"out_indices\": [3, 6, 9, 12],", "");
    assert_eq!(
        depth_anything_config_from_str(&named).unwrap().taps,
        vec![2, 5, 8, 11]
    );
}

/// A metric config is read, of its `max_depth`, and its lowering refused.
#[test]
fn test_metric_config() {
    let metric = SMALL.replace(
        "\"fusion_hidden_size\": 64,",
        "\"fusion_hidden_size\": 64, \"depth_estimation_type\": \"metric\", \"max_depth\": 20,",
    );
    let config = depth_anything_config_from_str(&metric).unwrap();
    assert_eq!(
        config.output,
        DepthAnythingOutput::Metric { max_depth: 20.0 }
    );
    ErrorMatcher::unsupported()
        .message_contains("metric depth head")
        .assert_err(&config.try_to_structure());
}

/// What bunsen's model can't take is refused, naming the field: another
/// model type, a `SwiGLU` backbone, another activation, a relative head
/// scaled, stage 0 tapped, a timm backbone; a reassemble width other than the
/// backbone's, or a depth type of neither kind, is malformed.
#[test]
fn test_refusals() {
    let unsupported = |json: String, message: &str| {
        ErrorMatcher::unsupported()
            .message_contains(message)
            .assert_err(&depth_anything_config_from_str(&json));
    };
    unsupported(SMALL.replace("\"depth_anything\"", "\"dpt\""), "model_type");
    unsupported(
        SMALL.replace("\"dinov2\"", "\"dinov2\", \"use_swiglu_ffn\": true"),
        "backbone_config.use_swiglu_ffn",
    );
    unsupported(
        SMALL.replace("\"dinov2\"", "\"dinov2\", \"hidden_act\": \"gelu_new\""),
        "backbone_config.hidden_act",
    );
    unsupported(
        SMALL.replace(
            "\"fusion_hidden_size\": 64,",
            "\"fusion_hidden_size\": 64, \"max_depth\": 2,",
        ),
        "max_depth",
    );
    unsupported(SMALL.replace("[3, 6, 9, 12]", "[0, 6, 9, 12]"), "stage 0");
    unsupported(
        SMALL.replace("\"backbone\": null", "\"backbone\": \"vit_small\""),
        "`backbone`",
    );
    let malformed = |json: String, message: &str| {
        ErrorMatcher::malformed()
            .message_contains(message)
            .assert_err(&depth_anything_config_from_str(&json));
    };
    malformed(
        SMALL.replace(
            "\"reassemble_hidden_size\": 384",
            "\"reassemble_hidden_size\": 768",
        ),
        "reassemble_hidden_size",
    );
    malformed(
        SMALL.replace(
            "\"fusion_hidden_size\": 64,",
            "\"fusion_hidden_size\": 64, \"depth_estimation_type\": \"absolute\",",
        ),
        "depth_estimation_type",
    );
}

/// The backbone's names land on the vision encoder's canonical ones, the
/// mask token dropped; the neck's and the head's on the dense model's paths,
/// the coarsest fusion layer's first unit dropped.
#[test]
fn test_depth_anything_rekey() {
    let config = depth_anything_config_from_str(SMALL).unwrap();
    let rekey = depth_anything_rekey(&config).unwrap();
    assert_rekeys(
        &rekey,
        [
            (
                "backbone.embeddings.cls_token",
                Some("backbone.encoder.tokens.cls_token"),
            ),
            ("backbone.embeddings.mask_token", None),
            (
                "backbone.embeddings.position_embeddings",
                Some("backbone.encoder.tokens.pos_embed"),
            ),
            (
                "backbone.embeddings.patch_embeddings.projection.weight",
                Some("backbone.encoder.patch_embed.projection.weight"),
            ),
            (
                "backbone.encoder.layer.11.attention.attention.value.bias",
                Some("backbone.encoder.stack.layers.11.attn.c_v.bias"),
            ),
            (
                "backbone.encoder.layer.0.layer_scale2.lambda1",
                Some("backbone.encoder.stack.layers.0.mlp_layer_scale"),
            ),
            (
                "backbone.encoder.layer.4.mlp.fc1.weight",
                Some("backbone.encoder.stack.layers.4.mlp.linear1.weight"),
            ),
            (
                "backbone.layernorm.bias",
                Some("backbone.encoder.stack.norm.bias"),
            ),
            (
                "neck.reassemble_stage.layers.0.projection.weight",
                Some("reassemble.levels.0.project.steps.0.conv.weight"),
            ),
            (
                "neck.reassemble_stage.layers.1.resize.bias",
                Some("reassemble.levels.1.resample.bias"),
            ),
            (
                "neck.reassemble_stage.layers.3.resize.weight",
                Some("reassemble.levels.3.resample.steps.0.conv.weight"),
            ),
            (
                "neck.convs.2.weight",
                Some("fusion.laterals.2.steps.0.conv.weight"),
            ),
            (
                "neck.fusion_stage.layers.0.residual_layer1.convolution2.weight",
                None,
            ),
            (
                "neck.fusion_stage.layers.0.residual_layer2.convolution1.weight",
                Some("fusion.laterals.3.steps.1.path.steps.0.conv.weight"),
            ),
            (
                "neck.fusion_stage.layers.0.projection.bias",
                Some("fusion.laterals.3.steps.2.conv.bias"),
            ),
            (
                "neck.fusion_stage.layers.3.residual_layer1.convolution2.bias",
                Some("fusion.laterals.0.steps.1.path.steps.1.conv.bias"),
            ),
            (
                "neck.fusion_stage.layers.2.residual_layer2.convolution1.weight",
                Some("fusion.passes.0.steps.1.fuse.steps.0.path.steps.0.conv.weight"),
            ),
            (
                "neck.fusion_stage.layers.3.projection.weight",
                Some("fusion.passes.0.steps.2.fuse.steps.1.conv.weight"),
            ),
            (
                "head.conv1.weight",
                Some("heads.0.stages.0.refine.steps.0.conv.weight"),
            ),
            (
                "head.conv2.bias",
                Some("heads.0.stages.1.refine.steps.0.conv.bias"),
            ),
            (
                "head.conv3.weight",
                Some("heads.0.stages.1.refine.steps.1.conv.weight"),
            ),
        ],
    );
}
