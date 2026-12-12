use alloc::format;

use super::*;
use crate::{
    burner::module::testing::assert_rekeys,
    errors::testing::ErrorMatcher,
    kits::images::{
        classification::beit::BeitContractConfig,
        support::timm::interop::{
            TimmModelConfigMirror,
            timm_model_config_from_str,
        },
    },
    support::testing::assert_config_eq,
};

/// A timm config of `architecture` with `num_classes` classes at `size`,
/// pooled as timm's `Beit` pools.
fn config(
    architecture: &str,
    num_classes: usize,
    size: usize,
) -> TimmModelConfigMirror {
    timm_model_config_from_str(&format!(
        r#"{{"architecture": "{architecture}", "num_classes": {num_classes},
            "num_features": 768, "global_pool": "avg", "pretrained_cfg": {{
            "input_size": [3, {size}, {size}], "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5]}}}}"#
    ))
    .unwrap()
}

/// Each architecture class is a timm architecture of its name; the classes are
/// the config's (an ImageNet-22k row's 21841).
#[test]
fn test_architecture_classes_map() {
    for name in crate::data::catalog::architecture_names("beit-classifier")
        .unwrap()
        .iter()
    {
        let mut want = crate::data::catalog::architecture_geometry::<BeitContractConfig>(
            "beit-classifier",
            &name,
        )
        .unwrap();
        want.vit.num_classes = 21841;
        assert_config_eq(
            name,
            &beit_contract_config(&config(name, 21841, want.vit.image_size)).unwrap(),
            &want,
        );
    }
    ErrorMatcher::unsupported()
        .message_contains("no `beit-classifier` architecture")
        .assert_err(&beit_contract_config(&config(
            "vit_base_patch16_224",
            1000,
            224,
        )));
}

/// timm's names onto the model's canonical ones, one of each kind; the
/// position index is dropped.
#[test]
fn test_beit_rekey() {
    assert_rekeys(
        &beit_rekey(),
        [
            ("patch_embed.proj.weight", "patch_embed.projection.weight"),
            ("cls_token", "tokens.cls_token"),
            ("blocks.0.norm1.weight", "stack.layers.0.attn_norm.weight"),
            ("blocks.0.attn.q.weight", "stack.layers.0.attn.c_q.weight"),
            ("blocks.0.attn.k.weight", "stack.layers.0.attn.c_k.weight"),
            ("blocks.0.attn.q_bias", "stack.layers.0.attn.c_q.bias"),
            ("blocks.1.attn.v_bias", "stack.layers.1.attn.c_v.bias"),
            (
                "blocks.1.attn.relative_position_bias_table",
                "stack.layers.1.attn.position_bias.bias.table",
            ),
            ("blocks.1.attn.proj.bias", "stack.layers.1.attn.c_proj.bias"),
            ("blocks.2.gamma_1", "stack.layers.2.attn_layer_scale"),
            ("blocks.2.gamma_2", "stack.layers.2.mlp_layer_scale"),
            ("blocks.11.norm2.bias", "stack.layers.11.mlp_norm.bias"),
            (
                "blocks.11.mlp.fc2.weight",
                "stack.layers.11.mlp.linear2.weight",
            ),
            ("fc_norm.weight", "head.fc_norm.weight"),
            ("head.bias", "head.fc.bias"),
        ],
    );
    assert_rekeys(
        &beit_rekey(),
        [("blocks.3.attn.relative_position_index", None)],
    );
}
