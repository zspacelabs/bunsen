//! The whole model: [`Mllama`].

use alloc::{
    format,
    vec::Vec,
};

use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::{
        Linear,
        LinearConfig,
        norm::RmsNormConfig,
    },
    prelude::{
        Bool,
        Int,
    },
    tensor::{
        DType,
        Device,
    },
};

use super::{
    MllamaVisionConfig,
    MllamaVisionMeta,
    MllamaVisionModel,
};
use crate::{
    blocks::{
        mlp::BunsenGatedMlpConfig,
        norm::BunsenNormalizationConfig,
        transformers::{
            attention::cross_attention::{
                BlindQuery,
                CrossAttentionConfig,
                CrossSides,
            },
            decoders::{
                causal::CausalDecoderBlockConfig,
                stack::DecoderStackSides,
            },
            embedding::RotarySet,
            models::language_decoder::{
                LmDecoderMeta,
                LmDecoderModel,
                LmDecoderOps,
                LmDecoderStructureConfig,
            },
        },
    },
    burner::module::{
        CanonicalKeys,
        ModuleInit,
        Rekey,
        ToStructureConfig,
    },
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
    kits::language::generation::attention_lm::AttentionLmContractConfig,
    ops::transformers::attention::KVCache,
};

/// The embedding rows past the vocabulary: `transformers`' Mllama embeds
/// `vocab_size + 8` tokens, the image token (`128256`) the first of them.
pub const MLLAMA_EXTRA_EMBEDDINGS: usize = 8;

/// Config for [`Mllama`]: its vision encoder, and its text decoder as a
/// Llama's, with cross-attention layers in place of the self-attention
/// layers at [`cross_layers`](Self::cross_layers).
#[derive(Config, Debug)]
pub struct MllamaConfig {
    /// The vision encoder.
    pub vision: MllamaVisionConfig,

    /// The text decoder, as a Llama: its sizes, rotary embedding and head,
    /// with no QK-norm and no experts.
    pub text: AttentionLmContractConfig,

    /// The layers that cross-attend to the image tokens, by index.
    pub cross_layers: Vec<usize>,

    /// The image token, a prompt's place for an image.
    pub image_token: usize,
}

impl MllamaConfig {
    /// A cross-attention layer: RMS norms, grouped-query cross attention
    /// onto the image tokens with RMS norms on its queries and keys (a query
    /// that sees no tile attends to every image token, as `transformers`'
    /// mask has it, and takes no feed-forward update), Llama's `SwiGLU`, and
    /// both sublayers' residuals gated by `tanh` of a scalar starting at 0.
    pub fn cross_layer(&self) -> CausalDecoderBlockConfig {
        let t = &self.text;
        let norm = BunsenNormalizationConfig::Rms(RmsNormConfig::new(0).with_epsilon(t.rms_eps));
        CausalDecoderBlockConfig::new(
            CrossAttentionConfig::new(t.n_heads, t.n_kv_heads, t.d_model)
                .with_head_dim(Some(t.head_dim))
                .with_norm(Some(norm.clone()))
                .with_blind_query(BlindQuery::AllKeys)
                .with_blind_feed_forward(false)
                .with_softmax_widening(t.softmax_widening)
                .into(),
            BunsenGatedMlpConfig::new(t.d_model, t.d_ff).into(),
        )
        .with_norm(norm)
        .with_tanh_gate(Some(0.0))
    }

    /// The text decoder's structure: the Llama's, its
    /// [`cross_layers`](Self::cross_layers) [cross-attention
    /// layers](Self::cross_layer), its embedding
    /// [`MLLAMA_EXTRA_EMBEDDINGS`] rows past the vocabulary.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, for a cross layer past the last layer; as
    /// the Llama's lowering.
    pub fn try_text_structure(&self) -> BunsenResult<LmDecoderStructureConfig> {
        let mut s = self.text.try_to_structure()?.try_to_structure()?;
        let n = s.decoder.stack.layers.len();
        for &i in &self.cross_layers {
            if i >= n {
                return Err(ConstraintError::new(
                    "MllamaConfig",
                    "cross_layers",
                    Rule::Relation {
                        lhs: ("cross_layers[_]".into(), i.to_string()),
                        op: "<",
                        rhs: ("text.n_layers".into(), n.to_string()),
                    },
                )
                .into());
            }
            s.decoder.stack.layers[i] = self.cross_layer();
        }
        s.embedding.n_vocab = self.text.n_vocab + MLLAMA_EXTRA_EMBEDDINGS;
        Ok(s)
    }
}

impl ModuleInit<Mllama> for MllamaConfig {
    /// # Errors
    /// As [`try_text_structure`](MllamaConfig::try_text_structure), and the parts'
    /// own builds; [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for
    /// an image token outside the embedding.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<Mllama> {
        let text = self.try_text_structure()?;
        if self.image_token >= text.n_vocab() {
            return Err(ConstraintError::new(
                "MllamaConfig",
                "image_token",
                Rule::Custom(format!(
                    "image token {} past the embedding's {} rows",
                    self.image_token,
                    text.n_vocab()
                )),
            )
            .into());
        }
        Ok(Mllama {
            vision_model: self.vision.try_init(device)?,
            multi_modal_projector: LinearConfig::new(self.vision.d_output(), self.text.d_model)
                .init(device),
            language_model: text.try_init(device)?,
            image_token: self.image_token,
        })
    }
}

/// Llama 3.2 Vision (`transformers`' `MllamaForConditionalGeneration`): the
/// [`MllamaVisionModel`] over a prompt's images, its tokens projected to the
/// text width, and a Llama decoder whose cross-attention layers attend to
/// them.
///
/// Built by [`MllamaConfig`].
///
/// ## Discussion
///
/// A text token sees the tiles of the image it follows (a run of image tokens
/// shares them), as the processor's cross-attention mask says
/// ([`cross_visible`](Self::cross_visible)). A token that sees none (text
/// before the first image) attends to every image token, and its
/// cross-attention layers' feed-forward update is dropped. With no image,
/// the cross-attention layers are skipped. The image tokens' keys and values
/// are kept in the KV cache's cross-attention slots, so a decode projects
/// them once.
#[derive(Module, Debug)]
pub struct Mllama {
    /// The vision encoder.
    pub vision_model: MllamaVisionModel,

    /// The vision features onto the text width, with a bias.
    pub multi_modal_projector: Linear,

    /// The text decoder.
    pub language_model: LmDecoderModel,

    /// The image token, a prompt's place for an image.
    pub image_token: usize,
}

impl Mllama {
    /// The image tokens of each prompt's images, as the cross-attention
    /// layers' source.
    ///
    /// # Arguments
    /// - `pixel_values`: `[B, I, max_tiles, channels, size, size]`.
    /// - `aspect_ratio_ids`: `[B, I]`.
    /// - `aspect_ratio_mask`: `[B, I, max_tiles]`.
    ///
    /// # Returns
    /// - `[B, I * max_tiles * tokens, d_text]`: every tile's tokens, in order,
    ///   padding tiles too.
    pub fn image_states(
        &self,
        pixel_values: Tensor<6>,
        aspect_ratio_ids: Tensor<2, Int>,
        aspect_ratio_mask: Tensor<3, Int>,
    ) -> Tensor<3> {
        let y = self
            .vision_model
            .forward(pixel_values, aspect_ratio_ids, aspect_ratio_mask);
        let [b, i, tiles, tokens, _] = y.dims();
        self.multi_modal_projector.forward(y).reshape([
            b,
            i * tiles * tokens,
            self.language_model.d_model(),
        ])
    }

    /// Which image tokens each text token sees: every token of the tiles the
    /// processor's cross-attention mask gives it.
    ///
    /// # Arguments
    /// - `cross_attention_mask`: `[B, T, I, max_tiles]`, 1 at the tiles each
    ///   text token attends to.
    ///
    /// # Returns
    /// - `[B, T, I * max_tiles * tokens]`.
    pub fn cross_visible(
        &self,
        cross_attention_mask: Tensor<4, Int>,
    ) -> Tensor<3, Bool> {
        let [b, t, i, tiles] = unpack_shape_contract!(
            ["B", "T", "I", "tiles"],
            &cross_attention_mask.dims(),
            &["B", "T", "I", "tiles"],
            &[("tiles", self.vision_model.max_tiles())]
        );
        let tokens = self.vision_model.n_tokens;
        cross_attention_mask
            .greater_elem(0)
            .unsqueeze_dim::<5>(4)
            .expand([b, t, i, tiles, tokens])
            .reshape([b, t, i * tiles * tokens])
    }

    /// The text decoder over `ids` at positions `start..start + seq`,
    /// through the cache when there is one, its cross-attention layers onto
    /// `cross`'s image tokens (or the cache's, set by an earlier call); with
    /// neither, they are skipped.
    ///
    /// # Arguments
    /// - `ids`: `[B, seq]` tokens.
    /// - `r_emb`: rotary tables covering `start + seq` positions.
    /// - `kv_cache`: the cache, at position `start`; `None` means `start` is 0
    ///   and nothing is kept.
    /// - `cross`: the image tokens ([`image_states`](Self::image_states)) and
    ///   which each text token sees ([`cross_visible`](Self::cross_visible),
    ///   the `seq` rows).
    ///
    /// # Returns
    /// - `[B, seq, d_text]`, normalized: the head's input.
    pub fn forward_hidden(
        &self,
        ids: Tensor<2, Int>,
        r_emb: &RotarySet,
        kv_cache: Option<&mut KVCache>,
        cross: CrossSides,
    ) -> Tensor<3> {
        let embeds = self.language_model.embed(ids);
        self.language_model.decoder.stack.forward_with(
            embeds,
            r_emb,
            kv_cache,
            DecoderStackSides {
                cross,
                ..Default::default()
            },
        )
    }
}

/// Its text decoder's meta: [`n_vocab`](LmDecoderMeta::n_vocab) is the
/// embedding's rows, [`MLLAMA_EXTRA_EMBEDDINGS`] past the vocabulary, and
/// [`n_logits`](LmDecoderMeta::n_logits) the head's, the vocabulary's.
impl LmDecoderMeta for Mllama {
    fn n_vocab(&self) -> usize {
        self.language_model.n_vocab()
    }

    fn n_logits(&self) -> usize {
        self.language_model.n_logits()
    }

    fn d_model(&self) -> usize {
        self.language_model.d_model()
    }

    fn n_layers(&self) -> usize {
        self.language_model.n_layers()
    }

    fn n_kv_heads(&self) -> usize {
        self.language_model.n_kv_heads()
    }

    fn head_dim(&self) -> usize {
        self.language_model.head_dim()
    }
}

/// Its text decoder's call API that says nothing of the forward: the token
/// embedding, the head (the logits over the vocabulary, the image token and
/// the rows past it excluded), the rotary tables and the dtype. An
/// [`Mllama`]'s forward is its own
/// ([`forward_hidden`](Mllama::forward_hidden), with the image tokens beside
/// the stack's input), so it is not an
/// [`LmPlainStackOps`](crate::blocks::transformers::models::language_decoder::LmPlainStackOps).
impl LmDecoderOps for Mllama {
    fn float_dtype(&self) -> DType {
        self.language_model.float_dtype()
    }

    fn rotary(
        &self,
        seq_len: usize,
        device: &Device,
    ) -> RotarySet {
        self.language_model.rotary(seq_len, device)
    }

    fn embed(
        &self,
        tokens: Tensor<2, Int>,
    ) -> Tensor<3> {
        self.language_model.embed(tokens)
    }

    fn logits(
        &self,
        hidden: Tensor<3>,
    ) -> Tensor<3> {
        self.language_model.logits(hidden)
    }
}

impl CanonicalKeys for Mllama {
    fn canonical_rekey(&self) -> Rekey {
        Rekey::keep_rest()
            .mount_canonical("vision_model.", &self.vision_model)
            .mount_canonical("language_model.", &self.language_model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        blocks::transformers::{
            decoders::stack::DecoderStackMeta,
            mixers::MixerSlotKind,
        },
        errors::testing::ErrorMatcher,
        support::testing::cpu_device,
    };

    fn config() -> MllamaConfig {
        MllamaConfig::new(
            MllamaVisionConfig::new(16, 2, 32, 4, 2, 28, 14, vec![1, 3]),
            AttentionLmContractConfig::new(64, 24, 5, 4, 2, 6, 48),
            vec![1, 3],
            64,
        )
    }

    /// The cross layers replace the self-attention layers at their indices;
    /// the embedding has 8 rows past the vocabulary, the head the
    /// vocabulary's.
    #[test]
    fn test_text_structure() {
        let s = config().try_text_structure().unwrap();
        use MixerSlotKind::*;
        assert_eq!(
            s.decoder.stack.layer_slot_kinds(),
            [Kv, Cross, Kv, Cross, Kv]
        );
        assert_eq!((s.n_vocab(), s.n_logits()), (72, 64));
        let model: Mllama = config().init(&cpu_device());
        assert_eq!(model.language_model.n_vocab(), 72);
    }

    /// A cross layer past the decoder, or an image token past the embedding,
    /// is refused.
    #[test]
    fn test_refusals() {
        ErrorMatcher::constraint()
            .message_contains("cross_layers")
            .assert_err(
                &MllamaConfig {
                    cross_layers: vec![5],
                    ..config()
                }
                .try_text_structure(),
            );
        ErrorMatcher::constraint()
            .message_contains("image token")
            .assert_err(&ModuleInit::<Mllama>::try_init(
                &MllamaConfig {
                    image_token: 72,
                    ..config()
                },
                &cpu_device(),
            ));
    }
}
