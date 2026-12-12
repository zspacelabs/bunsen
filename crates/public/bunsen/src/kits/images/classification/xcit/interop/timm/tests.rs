use alloc::format;

use super::*;
use crate::{
    blocks::transformers::models::vision_encoder::TokenPoolKind,
    burner::module::testing::assert_rekeys,
    errors::testing::ErrorMatcher,
    kits::images::{
        classification::xcit::XcitContractConfig,
        support::timm::interop::{
            TimmModelConfigMirror,
            timm_model_config_from_str,
        },
    },
    support::testing::assert_config_eq,
};

/// A timm config of `architecture` with `num_classes` classes at `size`,
/// pooled by `pool`.
fn config(
    architecture: &str,
    num_classes: usize,
    size: usize,
    pool: &str,
) -> TimmModelConfigMirror {
    timm_model_config_from_str(&format!(
        r#"{{"architecture": "{architecture}", "num_classes": {num_classes},
            "num_features": 384, "global_pool": "{pool}", "pretrained_cfg": {{
            "input_size": [3, {size}, {size}], "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225]}}}}"#
    ))
    .unwrap()
}

/// Each architecture class is a timm architecture of its name; the classes and
/// the pool are the config's; another pool, or another kit's architecture, is
/// `Unsupported`.
#[test]
fn test_architecture_classes_map() {
    for name in crate::data::catalog::architecture_names("xcit-classifier")
        .unwrap()
        .iter()
    {
        let mut want = crate::data::catalog::architecture_geometry::<XcitContractConfig>(
            "xcit-classifier",
            &name,
        )
        .unwrap();
        want.num_classes = 10;
        assert_config_eq(
            name,
            &xcit_contract_config(&config(name, 10, want.image_size, "token")).unwrap(),
            &want,
        );
    }
    let avg = xcit_contract_config(&config("xcit_nano_12_p8_224", 1000, 224, "avg")).unwrap();
    assert_eq!(avg.global_pool, TokenPoolKind::Avg);
    ErrorMatcher::unsupported()
        .message_contains("the xcit kit pools by token or avg")
        .assert_err(&xcit_contract_config(&config(
            "xcit_nano_12_p8_224",
            1000,
            224,
            "max",
        )));
    ErrorMatcher::unsupported()
        .message_contains("no `xcit-classifier` architecture")
        .assert_err(&xcit_contract_config(&config(
            "vit_base_patch16_224",
            1000,
            224,
            "token",
        )));
}

/// timm's names onto the model's, one of each kind.
#[test]
fn test_xcit_rekey() {
    assert_rekeys(
        &xcit_rekey(),
        [
            (
                "patch_embed.proj.0.0.weight",
                "patch_embed.stem.convs.0.conv.weight",
            ),
            (
                "patch_embed.proj.6.1.running_mean",
                "patch_embed.stem.convs.3.norm.running_mean",
            ),
            (
                "pos_embed.token_projection.weight",
                "tokens.fourier_pos.projection.weight",
            ),
            ("cls_token", "class_tail.cls_token"),
            ("blocks.0.norm1.weight", "stack.layers.0.attn.pre.weight"),
            ("blocks.0.norm3.bias", "stack.layers.0.local.pre.bias"),
            ("blocks.0.norm2.weight", "stack.layers.0.mlp.pre.weight"),
            (
                "blocks.1.attn.q.weight",
                "stack.layers.1.attn.branch.c_q.weight",
            ),
            (
                "blocks.1.attn.proj.bias",
                "stack.layers.1.attn.branch.c_proj.bias",
            ),
            (
                "blocks.1.attn.temperature",
                "stack.layers.1.attn.branch.temperature",
            ),
            (
                "blocks.2.local_mp.conv1.weight",
                "stack.layers.2.local.branch.conv1.weight",
            ),
            (
                "blocks.2.local_mp.bn.running_var",
                "stack.layers.2.local.branch.norm.running_var",
            ),
            (
                "blocks.11.mlp.fc2.bias",
                "stack.layers.11.mlp.branch.linear2.bias",
            ),
            ("blocks.3.gamma1", "stack.layers.3.attn.scale"),
            ("blocks.3.gamma3", "stack.layers.3.local.scale"),
            ("blocks.3.gamma2", "stack.layers.3.mlp.scale"),
            (
                "cls_attn_blocks.0.attn.k.weight",
                "class_tail.layers.0.attn.c_k.weight",
            ),
            (
                "cls_attn_blocks.1.norm2.bias",
                "class_tail.layers.1.mlp_norm.bias",
            ),
            (
                "cls_attn_blocks.1.gamma1",
                "class_tail.layers.1.attn_layer_scale",
            ),
            (
                "cls_attn_blocks.0.mlp.fc1.weight",
                "class_tail.layers.0.mlp.linear1.weight",
            ),
            ("norm.weight", "class_tail.norm.weight"),
            ("head.bias", "head.fc.bias"),
        ],
    );
    assert_eq!(
        xcit_rekey().apply("patch_embed.proj.0.1.num_batches_tracked"),
        None
    );
}
