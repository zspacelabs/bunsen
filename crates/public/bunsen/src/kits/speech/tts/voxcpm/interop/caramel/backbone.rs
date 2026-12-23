//! The language models' and their joins' names.

use crate::{
    burner::module::Rekey,
    kits::speech::tts::voxcpm::interop::caramel::caramel_stack_rekey,
};

/// The base language model's prefix in Caramel-2's `model.safetensors`.
pub const CARAMEL_BASE_LM_PREFIX: &str = "base_lm.";

/// The residual language model's prefix in Caramel-2's `model.safetensors`.
pub const CARAMEL_RESIDUAL_LM_PREFIX: &str = "residual_lm.";

/// The language models' and their joins' names, at the root of Caramel-2's
/// `model.safetensors`, onto a
/// [`VoxCpmBackbone`](crate::kits::speech::tts::voxcpm::blocks::VoxCpmBackbone)'s
/// canonical ones: the text embedding (`base_lm.embed_tokens`, the
/// backbone's `embedding`); each stack (below [`CARAMEL_BASE_LM_PREFIX`] and
/// [`CARAMEL_RESIDUAL_LM_PREFIX`]) by [`caramel_stack_rekey`]; the
/// quantization (`fsq_layer`, the backbone's `fsq`); and the projections,
/// `enc_to_lm_proj`, `lm_to_dit_proj`, `res_to_dit_proj`,
/// `fusion_concat_proj`, `stop_proj` and `stop_head`, as they are. Anything
/// else (the local stacks' tensors) is dropped.
pub fn caramel_backbone_rekey() -> Rekey {
    let mut rekey = Rekey::drop_rest()
        .rename("base_lm.embed_tokens.", "embedding.")
        .mount(
            CARAMEL_BASE_LM_PREFIX,
            CARAMEL_BASE_LM_PREFIX,
            caramel_stack_rekey(),
        )
        .mount(
            CARAMEL_RESIDUAL_LM_PREFIX,
            CARAMEL_RESIDUAL_LM_PREFIX,
            caramel_stack_rekey(),
        )
        .rename("fsq_layer.", "fsq.");
    for proj in [
        "enc_to_lm_proj.",
        "lm_to_dit_proj.",
        "res_to_dit_proj.",
        "fusion_concat_proj.",
        "stop_proj.",
        "stop_head.",
    ] {
        rekey = rekey.rename(proj, proj);
    }
    rekey
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::burner::module::testing::assert_rekeys;

    /// Every kind of name the map takes, and names it drops.
    #[test]
    fn test_backbone_rekey() {
        assert_rekeys(
            &caramel_backbone_rekey(),
            [
                ("base_lm.embed_tokens.weight", Some("embedding.weight")),
                (
                    "base_lm.layers.1.self_attn.k_proj.weight",
                    Some("base_lm.layers.1.attn.c_k.weight"),
                ),
                (
                    "base_lm.layers.0.mlp.up_proj.weight",
                    Some("base_lm.layers.0.mlp.up_proj.weight"),
                ),
                ("base_lm.norm.weight", Some("base_lm.norm.weight")),
                (
                    "residual_lm.layers.3.self_attn.v_proj.weight",
                    Some("residual_lm.layers.3.attn.c_v.weight"),
                ),
                (
                    "residual_lm.layers.0.input_layernorm.weight",
                    Some("residual_lm.layers.0.attn_norm.weight"),
                ),
                ("residual_lm.norm.weight", Some("residual_lm.norm.weight")),
                ("fsq_layer.in_proj.weight", Some("fsq.in_proj.weight")),
                ("fsq_layer.out_proj.bias", Some("fsq.out_proj.bias")),
                ("enc_to_lm_proj.weight", Some("enc_to_lm_proj.weight")),
                ("lm_to_dit_proj.bias", Some("lm_to_dit_proj.bias")),
                ("res_to_dit_proj.weight", Some("res_to_dit_proj.weight")),
                (
                    "fusion_concat_proj.weight",
                    Some("fusion_concat_proj.weight"),
                ),
                ("stop_proj.bias", Some("stop_proj.bias")),
                ("stop_head.weight", Some("stop_head.weight")),
                ("feat_encoder.in_proj.weight", None),
                ("feat_decoder.estimator.out_proj.weight", None),
                ("base_lm.rotary.inv_freq", None),
            ],
        );
    }
}
