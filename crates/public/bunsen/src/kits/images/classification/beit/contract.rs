//! `BEiT`'s policy: a `ViT`'s geometry, and `BEiT`'s attention.

use burn::config::Config;

use crate::{
    blocks::transformers::{
        attention::position_bias::GridPositionBiasConfig,
        mixers::TokenMixerConfig,
        models::vision_encoder::{
            VisionEncoderMeta,
            VisionEncoderStackConfig,
            VisionEncoderStructureConfig,
        },
    },
    burner::module::ToStructureConfig,
    errors::{
        BunsenResult,
        ConstraintError,
    },
    kits::images::classification::vit::ViTContractConfig,
};

/// A `BEiT`'s policy, by timm's `Beit` knobs, lowering to the generic
/// [`VisionEncoderStructureConfig`]: the `ViT` of its geometry, pooled and
/// normed as timm's `Beit` is, and `BEiT`'s attention.
///
/// timm's `Beit` is a `ViT` in its geometry: a class token, pre-norm layers
/// with layer scale (`gamma_1`, `gamma_2`), the patch tokens' mean and a
/// norm after it (`fc_norm`, `use_fc_norm` with the `avg` pool), and a
/// classifier. Its attention differs: the query and value projections are
/// biased and the key projection is not (`q_bias`, `v_bias`), and each layer
/// adds its own relative position bias over the patch grid and the class
/// token (`relative_position_bias_table`, `use_rel_pos_bias`), where a `ViT`
/// learns an absolute position embedding (`BEiT`'s `use_abs_pos_emb`, off in
/// timm's checkpoints).
#[derive(Config, Debug)]
pub struct BeitContractConfig {
    /// The `ViT` it is: its sizes, tokens, norms and head. Its `qkv_bias` is
    /// `BEiT`'s query and value biases, never a key bias.
    pub vit: ViTContractConfig,

    /// Whether it learns an absolute position embedding (timm's
    /// `use_abs_pos_emb`).
    #[config(default = false)]
    pub abs_pos_embed: bool,

    /// Whether each layer adds its own relative position bias over the patch
    /// grid and the class token (timm's `use_rel_pos_bias`).
    #[config(default = true)]
    pub rel_pos_bias: bool,
}

impl ToStructureConfig for BeitContractConfig {
    type Structure = VisionEncoderStructureConfig;

    /// The `ViT`'s structure, with `BEiT`'s attention: no key bias, and a
    /// relative position bias per layer when
    /// [`rel_pos_bias`](Self::rel_pos_bias); the position embedding only with
    /// [`abs_pos_embed`](Self::abs_pos_embed).
    ///
    /// # Errors
    ///
    /// As the `ViT`'s lowering;
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal) for a relative
    /// position bias without the class token, whose rows its table has.
    fn try_to_structure(&self) -> BunsenResult<VisionEncoderStructureConfig> {
        let mut structure = self.vit.try_to_structure()?;
        if self.rel_pos_bias && !self.vit.class_token {
            return Err(ConstraintError::custom(
                "BeitContractConfig",
                "vit.class_token",
                "a relative position bias has rows for the class token",
            )
            .into());
        }
        structure.tokens.pos_embed = self.abs_pos_embed;
        let bias = self
            .rel_pos_bias
            .then(|| GridPositionBiasConfig::new(structure.grid()).with_class_token(true));
        let VisionEncoderStackConfig::Decoder(stack) = &mut structure.stack else {
            unreachable!("a ViT's transformer is a decoder stack");
        };
        for layer in &mut stack.layers {
            if let TokenMixerConfig::Attention(attn) = &mut layer.attn {
                attn.key_bias = Some(false);
                attn.position_bias = bias.clone();
            }
        }
        Ok(structure)
    }
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::transformers::models::vision_encoder::{
            TokenPoolKind,
            VisionEncoderModel,
        },
        burner::module::ModuleInit,
        errors::testing::ErrorMatcher,
        support::testing::cpu_device,
    };

    fn tiny() -> ViTContractConfig {
        ViTContractConfig::new(16, 4, 8, 2, 2, 5)
            .with_global_pool(TokenPoolKind::Avg)
            .with_layer_scale(true)
    }

    /// Each layer's attention has the query and value biases, no key bias,
    /// and its own position bias over the grid and the class token; there is
    /// no position embedding.
    #[test]
    #[serial]
    fn test_lowering() {
        let device = cpu_device();
        let config = BeitContractConfig::new(tiny());
        let structure = config.to_structure();
        assert!(!structure.tokens.pos_embed);
        let model: VisionEncoderModel = config.init(&device);
        assert!(model.tokens.pos_embed.is_none());
        for layer in &model.stack.decoder().unwrap().layers {
            let attn = layer.attn.branch.attention();
            assert!(attn.c_q.bias.is_some() && attn.c_v.bias.is_some());
            assert!(attn.c_k.bias.is_none());
            assert_eq!(attn.position_bias.as_ref().unwrap().n_tokens(), 17);
        }
        assert!(model.head.fc_norm.is_some());

        let plain = BeitContractConfig::new(tiny())
            .with_rel_pos_bias(false)
            .with_abs_pos_embed(true);
        let model: VisionEncoderModel = plain.init(&device);
        assert!(model.tokens.pos_embed.is_some());
        assert!(
            model.stack.decoder().unwrap().layers[0]
                .attn
                .branch
                .attention()
                .position_bias
                .is_none()
        );
    }

    /// A relative position bias needs the class token its table has rows
    /// for.
    #[test]
    fn test_a_bias_without_a_class_token_is_illegal() {
        ErrorMatcher::illegal()
            .message_contains("rows for the class token")
            .assert_err(
                &BeitContractConfig::new(tiny().with_class_token(false)).try_to_structure(),
            );
    }
}
