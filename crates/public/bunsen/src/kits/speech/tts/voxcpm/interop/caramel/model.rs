//! The whole `model.safetensors`' names.

use crate::{
    burner::module::Rekey,
    kits::speech::tts::voxcpm::{
        blocks::VoxCpmLocalEncoderMeta,
        interop::caramel::{
            CARAMEL_LOCAL_DIT_PREFIX,
            CARAMEL_LOCAL_ENCODER_PREFIX,
            caramel_backbone_rekey,
            caramel_local_dit_rekey,
            caramel_local_encoder_rekey,
        },
    },
};

/// Every name of Caramel-2's `model.safetensors` onto a
/// [`VoxCpmModel`](crate::kits::speech::tts::voxcpm::blocks::VoxCpmModel)'s
/// canonical ones: the local encoder's (below
/// [`CARAMEL_LOCAL_ENCODER_PREFIX`], to `local_encoder.`, by
/// [`caramel_local_encoder_rekey`] over `encoder`'s width), the local
/// diffusion transformer's (below [`CARAMEL_LOCAL_DIT_PREFIX`], to
/// `local_dit.`, by [`caramel_local_dit_rekey`]), and the rest (to
/// `backbone.`, by [`caramel_backbone_rekey`]). A name none of them claims is
/// dropped.
pub fn caramel_model_rekey(encoder: &impl VoxCpmLocalEncoderMeta) -> Rekey {
    Rekey::drop_rest()
        .mount(
            CARAMEL_LOCAL_ENCODER_PREFIX,
            "local_encoder.",
            caramel_local_encoder_rekey(encoder),
        )
        .mount(
            CARAMEL_LOCAL_DIT_PREFIX,
            "local_dit.",
            caramel_local_dit_rekey(),
        )
        .mount("", "backbone.", caramel_backbone_rekey())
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

    /// Each part's names reach its mount; names no part claims are dropped.
    #[test]
    fn test_model_rekey() {
        let encoder =
            VoxCpmLocalEncoderConfig::new(AttentionLmContractConfig::new(0, 16, 2, 4, 2, 8, 24), 8);
        assert_rekeys(
            &caramel_model_rekey(&encoder),
            [
                (
                    "feat_encoder.special_token",
                    Some("local_encoder.special_token"),
                ),
                (
                    "feat_encoder.encoder.layers.1.self_attn.q_proj.weight",
                    Some("local_encoder.stack.layers.1.attn.c_q.weight"),
                ),
                (
                    "feat_decoder.estimator.time_mlp.linear_1.weight",
                    Some("local_dit.time_mlp.linear1.weight"),
                ),
                (
                    "feat_decoder.estimator.decoder.norm.weight",
                    Some("local_dit.stack.norm.weight"),
                ),
                (
                    "base_lm.embed_tokens.weight",
                    Some("backbone.embedding.weight"),
                ),
                (
                    "residual_lm.layers.0.mlp.down_proj.weight",
                    Some("backbone.residual_lm.layers.0.mlp.down_proj.weight"),
                ),
                ("stop_head.weight", Some("backbone.stop_head.weight")),
                ("feat_decoder.other.weight", None),
                ("feat_encoder.rotary.inv_freq", None),
                ("unknown.weight", None),
            ],
        );
    }
}
