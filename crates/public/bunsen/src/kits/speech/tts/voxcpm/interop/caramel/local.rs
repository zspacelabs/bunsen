//! The local encoder's and local diffusion transformer's names.

use crate::{
    burner::module::{
        Rekey,
        TensorLoadTransform,
    },
    kits::{
        speech::tts::voxcpm::blocks::VoxCpmLocalEncoderMeta,
        support::transformers::interop::llama_layer_rekey,
    },
};

/// The prefix of the local encoder's tensors in Caramel-2's
/// `model.safetensors`.
pub const CARAMEL_LOCAL_ENCODER_PREFIX: &str = "feat_encoder.";

/// The prefix of the local diffusion transformer's tensors in Caramel-2's
/// `model.safetensors`.
pub const CARAMEL_LOCAL_DIT_PREFIX: &str = "feat_decoder.estimator.";

/// A stack's names onto a
/// [`DecoderStack`](crate::blocks::transformers::decoders::stack::DecoderStack)'s
/// canonical ones: each of `layers.{i}` by the Llama line's
/// ([`llama_layer_rekey`]), and the final norm, `norm`. Anything else is
/// dropped.
pub fn caramel_stack_rekey() -> Rekey {
    Rekey::drop_rest()
        .mount_indexed("layers.", "layers.", llama_layer_rekey())
        .rename("norm.", "norm.")
}

/// The local encoder's names, without [`CARAMEL_LOCAL_ENCODER_PREFIX`],
/// onto a
/// [`VoxCpmLocalEncoder`](crate::kits::speech::tts::voxcpm::blocks::VoxCpmLocalEncoder)'s
/// canonical ones: `special_token` (stored `[1, 1, 1, H]`, loaded `[H]`),
/// `in_proj`, and the stack, `encoder`, by [`caramel_stack_rekey`].
/// Anything else is dropped.
pub fn caramel_local_encoder_rekey(encoder: &impl VoxCpmLocalEncoderMeta) -> Rekey {
    Rekey::drop_rest()
        .exact("special_token", "special_token")
        .rename("in_proj.", "in_proj.")
        .mount("encoder.", "stack.", caramel_stack_rekey())
        .transform(
            "special_token",
            TensorLoadTransform::reshape([encoder.d_model()]),
        )
}

/// The local diffusion transformer's names, without
/// [`CARAMEL_LOCAL_DIT_PREFIX`], onto a
/// [`VoxCpmLocalDit`](crate::kits::speech::tts::voxcpm::blocks::VoxCpmLocalDit)'s
/// canonical ones: the three projections (`in_proj`, `cond_proj`,
/// `out_proj`), the time MLPs (`time_mlp` and `delta_time_mlp`, each
/// `linear_1` and `linear_2`), and the stack, `decoder`, by
/// [`caramel_stack_rekey`]. Anything else is dropped.
pub fn caramel_local_dit_rekey() -> Rekey {
    let mlp = || {
        Rekey::drop_rest()
            .rename("linear_1.", "linear1.")
            .rename("linear_2.", "linear2.")
    };
    Rekey::drop_rest()
        .rename("in_proj.", "in_proj.")
        .rename("cond_proj.", "cond_proj.")
        .rename("out_proj.", "out_proj.")
        .mount("time_mlp.", "time_mlp.", mlp())
        .mount("delta_time_mlp.", "delta_time_mlp.", mlp())
        .mount("decoder.", "stack.", caramel_stack_rekey())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        burner::module::testing::assert_rekeys,
        kits::{
            language::generation::attention_lm::AttentionLmContractConfig,
            speech::tts::voxcpm::blocks::VoxCpmLocalEncoderConfig,
        },
    };

    /// Every kind of name each map takes, and a name it drops.
    #[test]
    fn test_local_rekeys() {
        let encoder =
            VoxCpmLocalEncoderConfig::new(AttentionLmContractConfig::new(0, 16, 2, 4, 2, 8, 24), 8);
        assert_rekeys(
            &caramel_local_encoder_rekey(&encoder),
            [
                ("special_token", Some("special_token")),
                ("in_proj.weight", Some("in_proj.weight")),
                ("in_proj.bias", Some("in_proj.bias")),
                (
                    "encoder.layers.1.self_attn.q_proj.weight",
                    Some("stack.layers.1.attn.c_q.weight"),
                ),
                (
                    "encoder.layers.0.self_attn.o_proj.weight",
                    Some("stack.layers.0.attn.c_proj.weight"),
                ),
                (
                    "encoder.layers.0.input_layernorm.weight",
                    Some("stack.layers.0.attn_norm.weight"),
                ),
                (
                    "encoder.layers.0.post_attention_layernorm.weight",
                    Some("stack.layers.0.mlp_norm.weight"),
                ),
                (
                    "encoder.layers.0.mlp.gate_proj.weight",
                    Some("stack.layers.0.mlp.gate_proj.weight"),
                ),
                ("encoder.norm.weight", Some("stack.norm.weight")),
                ("encoder.rotary.inv_freq", None),
                ("out_proj.weight", None),
            ],
        );
        assert_rekeys(
            &caramel_local_dit_rekey(),
            [
                ("in_proj.bias", Some("in_proj.bias")),
                ("cond_proj.weight", Some("cond_proj.weight")),
                ("out_proj.weight", Some("out_proj.weight")),
                ("time_mlp.linear_1.weight", Some("time_mlp.linear1.weight")),
                ("time_mlp.linear_2.bias", Some("time_mlp.linear2.bias")),
                (
                    "delta_time_mlp.linear_1.bias",
                    Some("delta_time_mlp.linear1.bias"),
                ),
                (
                    "decoder.layers.2.mlp.down_proj.weight",
                    Some("stack.layers.2.mlp.down_proj.weight"),
                ),
                ("decoder.norm.weight", Some("stack.norm.weight")),
                ("time_embeddings.weight", None),
            ],
        );
    }
}
