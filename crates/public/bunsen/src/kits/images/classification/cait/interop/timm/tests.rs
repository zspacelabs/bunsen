use alloc::format;

use super::*;
use crate::{
    burner::module::{
        ToStructureConfig,
        testing::assert_rekeys,
    },
    data::catalog::{
        architecture_geometry,
        architecture_names,
    },
    errors::testing::ErrorMatcher,
    kits::images::{
        classification::cait::CaiTContractConfig,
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

/// Each architecture class is a timm architecture of its name; the classes are
/// the config's; an `avg` pool lowers too, without a pool's norm.
#[test]
fn test_architecture_classes_map() {
    for name in architecture_names("cait-classifier").unwrap().iter() {
        let mut want =
            architecture_geometry::<CaiTContractConfig>("cait-classifier", &name).unwrap();
        want.vit.num_classes = 10;
        assert_config_eq(
            name,
            &cait_contract_config(&config(name, 10, want.vit.image_size, "token")).unwrap(),
            &want,
        );
    }
    let avg = cait_contract_config(&config("cait_xxs24_224", 1000, 224, "avg")).unwrap();
    assert!(!avg.vit.uses_fc_norm());
    ToStructureConfig::try_to_structure(&avg).unwrap();
    ErrorMatcher::unsupported()
        .message_contains("no `cait-classifier` architecture")
        .assert_err(&cait_contract_config(&config(
            "vit_base_patch16_224",
            1000,
            224,
            "token",
        )));
}

/// timm's names onto the model's canonical ones, one of each kind.
#[test]
fn test_cait_rekey() {
    assert_rekeys(
        &cait_rekey(),
        [
            ("patch_embed.proj.weight", "patch_embed.projection.weight"),
            ("pos_embed", "tokens.pos_embed"),
            ("cls_token", "class_tail.cls_token"),
            ("blocks.0.norm1.weight", "stack.layers.0.attn_norm.weight"),
            ("blocks.0.attn.q.weight", "stack.layers.0.attn.c_q.weight"),
            ("blocks.0.attn.v.bias", "stack.layers.0.attn.c_v.bias"),
            (
                "blocks.1.attn.proj_l.weight",
                "stack.layers.1.attn.talking_heads.proj_l.weight",
            ),
            (
                "blocks.1.attn.proj_w.bias",
                "stack.layers.1.attn.talking_heads.proj_w.bias",
            ),
            ("blocks.1.attn.proj.bias", "stack.layers.1.attn.c_proj.bias"),
            ("blocks.2.gamma_1", "stack.layers.2.attn_layer_scale"),
            (
                "blocks.23.mlp.fc2.weight",
                "stack.layers.23.mlp.linear2.weight",
            ),
            (
                "blocks_token_only.0.attn.k.weight",
                "class_tail.layers.0.attn.c_k.weight",
            ),
            (
                "blocks_token_only.0.norm2.bias",
                "class_tail.layers.0.mlp_norm.bias",
            ),
            (
                "blocks_token_only.1.gamma_1",
                "class_tail.layers.1.attn_layer_scale",
            ),
            (
                "blocks_token_only.1.mlp.fc1.weight",
                "class_tail.layers.1.mlp.linear1.weight",
            ),
            ("norm.weight", "class_tail.norm.weight"),
            ("head.bias", "head.fc.bias"),
        ],
    );
}
