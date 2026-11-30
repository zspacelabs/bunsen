//! `CaiT`'s policy: a `ViT`, talking heads, a class-attention tail.

use alloc::vec;

use burn::config::Config;

use crate::{
    blocks::{
        mlp::BunsenMlpConfig,
        norm::BunsenNormalizationConfig,
        transformers::{
            attention::class_attention::ClassAttentionConfig,
            mixers::TokenMixerConfig,
            models::vision_encoder::{
                ClassAttentionBlockConfig,
                ClassAttentionTailConfig,
                VisionEncoderStackConfig,
                VisionEncoderStructureConfig,
            },
        },
    },
    burner::module::ToStructureConfig,
    errors::{
        BunsenResult,
        ConstraintError,
    },
    kits::images::classification::vit::ViTContractConfig,
};

/// A `CaiT`'s policy, by timm's `Cait` knobs, lowering to the generic
/// [`VisionEncoderStructureConfig`]: the `ViT` of its geometry, talking-heads
/// attention, and a class-attention tail that brings the class token after
/// the transformer.
///
/// timm's `Cait` is a `ViT` in its geometry: pre-norm layers with layer
/// scale (`gamma_1`, `gamma_2`), a learnt position embedding over the patch
/// tokens, the class token's pool (or the patch tokens' mean) and a
/// classifier. Its attention mixes its heads' scores before the softmax and
/// its weights after it (`TalkingHeadAttn`, `proj_l` and `proj_w`). Its class
/// token joins after the transformer, in its class-attention blocks
/// (`blocks_token_only`: the class token's attention over every token, then
/// its MLP, the patch tokens passing through), and the final norm follows
/// them.
#[derive(Config, Debug)]
pub struct CaitContractConfig {
    /// The `ViT` it is: its sizes, norm, pool and head, with a class token
    /// (which joins in the tail) and the final norm (which follows the tail).
    pub vit: ViTContractConfig,

    /// The class-attention blocks (timm's `depth_token_only`).
    #[config(default = 2)]
    pub class_depth: usize,

    /// Their MLPs' hidden width over the token width (timm's
    /// `mlp_ratio_token_only`).
    #[config(default = 4.0)]
    pub class_mlp_ratio: f64,
}

impl ToStructureConfig for CaitContractConfig {
    type Structure = VisionEncoderStructureConfig;

    /// The `ViT`'s structure with talking heads in every layer, its class
    /// token and final norm moved into a class-attention tail of
    /// [`class_depth`](Self::class_depth) blocks, biased as the `ViT`'s
    /// projections, with layer scale as its layers have it.
    ///
    /// # Errors
    ///
    /// As the `ViT`'s lowering;
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal) for a `ViT` with
    /// no class token, with prefix tokens past it, with no final norm, or
    /// whose pool normalises (`fc_norm`): the tail brings the class token and
    /// the final norm.
    fn try_to_structure(&self) -> BunsenResult<VisionEncoderStructureConfig> {
        let vit = &self.vit;
        let refuse = |field: &'static str,
                      why: &'static str|
         -> BunsenResult<VisionEncoderStructureConfig> {
            Err(ConstraintError::custom("CaitContractConfig", field, why).into())
        };
        if !vit.class_token || vit.reg_tokens != 0 {
            return refuse(
                "vit.class_token",
                "the class-attention tail brings one class token, and no others",
            );
        }
        if !vit.uses_last_norm() {
            return refuse(
                "vit.final_norm",
                "the final norm follows the class-attention tail, before the pool",
            );
        }
        if self.class_depth == 0 {
            return Err(ConstraintError::zero_or_empty("CaitContractConfig", "class_depth").into());
        }
        let mut structure = vit.try_to_structure()?;
        let VisionEncoderStackConfig::Decoder(stack) = &mut structure.stack else {
            unreachable!("a ViT's transformer is a decoder stack");
        };
        for layer in &mut stack.layers {
            if let TokenMixerConfig::Attention(attn) = &mut layer.attn {
                attn.talking_heads = true;
            }
        }
        let d = vit.embed_dim;
        let norm = vit.norm.clone().with_num_features(d);
        let hidden = (d as f64 * self.class_mlp_ratio) as usize;
        let block = ClassAttentionBlockConfig::new(
            ClassAttentionConfig::new(d, vit.num_heads).with_qkv_bias(vit.qkv_bias),
            BunsenMlpConfig::new(d, hidden, d)
                .with_act(vit.act.clone())
                .with_bias(true)
                .into(),
            norm.clone(),
        )
        .with_layer_scale(vit.layer_scale);
        structure.tokens.class_token = false;
        stack.norm = BunsenNormalizationConfig::Identity;
        Ok(
            structure.with_class_tail(Some(ClassAttentionTailConfig::new(
                vec![block; self.class_depth],
                norm,
            ))),
        )
    }
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::transformers::models::vision_encoder::{
            ClassAttentionUpdate,
            TokenPoolKind,
            VisionEncoderMeta,
            VisionEncoderModel,
        },
        burner::module::ModuleInit,
        errors::testing::ErrorMatcher,
        support::testing::cpu_device,
    };

    fn tiny() -> ViTContractConfig {
        ViTContractConfig::new(16, 4, 8, 2, 2, 5).with_layer_scale(true)
    }

    /// Every layer's attention talks across heads; the class token is the
    /// tail's, after the transformer, whose norm the tail's is; the head
    /// reads the class token.
    #[test]
    #[serial]
    fn test_lowering() {
        let device = cpu_device();
        let config = CaitContractConfig::new(tiny());
        let model: VisionEncoderModel = config.init(&device);
        assert!(model.tokens.cls_token.is_none());
        assert!(model.tokens.pos_embed.is_some());
        for layer in &model.stack.decoder().unwrap().layers {
            assert!(layer.attn.branch.attention().talking_heads.is_some());
        }
        let tail = model.class_tail.as_ref().unwrap();
        assert_eq!(tail.layers.len(), 2);
        for block in &tail.layers {
            assert_eq!(block.update, ClassAttentionUpdate::ClassOnly);
            assert!(block.attn_layer_scale.is_some());
            assert!(block.attn.c_q.bias.is_some());
        }
        assert_eq!(model.n_prefix(), 1);
        assert!(model.head.fc_norm.is_none());

        let avg = CaitContractConfig::new(
            tiny()
                .with_global_pool(TokenPoolKind::Avg)
                .with_fc_norm(Some(false)),
        )
        .with_class_depth(1);
        let model: VisionEncoderModel = avg.init(&device);
        assert_eq!(model.class_tail.as_ref().unwrap().layers.len(), 1);
    }

    /// The tail brings the class token and the final norm: a `ViT` without
    /// them, or with other prefix tokens or a pool's norm, is `Illegal`.
    #[test]
    fn test_refusals() {
        for (vit, message) in [
            (
                tiny()
                    .with_class_token(false)
                    .with_global_pool(TokenPoolKind::Avg),
                "brings one class token",
            ),
            (tiny().with_reg_tokens(2), "brings one class token"),
            (tiny().with_final_norm(false), "the final norm follows"),
            (
                tiny().with_global_pool(TokenPoolKind::Avg),
                "the final norm follows",
            ),
        ] {
            ErrorMatcher::illegal()
                .message_contains(message)
                .assert_err(&CaitContractConfig::new(vit).try_to_structure());
        }
        ErrorMatcher::illegal()
            .message_contains("class_depth")
            .assert_err(
                &CaitContractConfig::new(tiny())
                    .with_class_depth(0)
                    .try_to_structure(),
            );
    }
}
