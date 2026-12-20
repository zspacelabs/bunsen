//! The `OLMoE` decoder.
use burn::{
    config::Config,
    nn::norm::RmsNormConfig,
    tensor::FloatDType,
};

use crate::{
    blocks::{
        mlp::BunsenGatedMlpConfig,
        norm::BunsenNormalizationConfig,
        transformers::{
            attention::csa::{
                CausalSelfAttentionConfig,
                QkNormPlacement,
            },
            decoders::{
                causal::CausalDecoderBlockConfig,
                stack::UniformStackConfig,
            },
            embedding::{
                RotaryDirection,
                RotaryEmbeddingConfig,
            },
            mlp::TransformerFeedForwardConfig,
            models::language_decoder::{
                LmContractMeta,
                LmDecoderMeta,
                LmDecoderVariantConfig,
                LmSparseMoeConfig,
            },
        },
    },
    burner::{
        module::ToStructureConfig,
        tensor::Widening,
    },
    errors::BunsenResult,
    ops::transformers::attention::{
        KVCacheConfig,
        KVCacheModel,
    },
};

/// Config for [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel):
/// an `OLMoE`, `transformers`' `OlmoeConfig`, as far as a decode needs it.
///
/// Every layer is alike: a pre-norm residual block of causal self-attention,
/// then a sparse mixture of experts ([`moe`](Self::moe)) or, without one, a
/// dense `SwiGLU`. The attention normalizes its queries and keys
/// ([`qk_norm_placement`](Self::qk_norm_placement); `OLMoE`'s is over each
/// projection's whole width, before splitting them into heads) and rotates
/// them ([`rotary_direction`](Self::rotary_direction), `OLMoE`'s
/// `rotate_half`; base [`rope_theta`](Self::rope_theta)). The embedding is a
/// plain table; the head a projection of its own unless
/// [`tied_head`](Self::tied_head). Every norm is an RMS norm at
/// [`rms_eps`](Self::rms_eps).
///
/// `transformers`' `clip_qkv` (a clamp of the queries, keys and values) has
/// no field: bunsen's attention has no clamp, it is unset in every published
/// `OLMoE`, and the reader refuses a config that sets it.
///
/// Implements [`LmDecoderMeta`] and [`LmContractMeta`].
#[derive(Config, Debug)]
pub struct OlmoeContractConfig {
    /// The token count: the embedding's rows, which may exceed the
    /// tokenizer's ids.
    pub n_vocab: usize,

    /// The model width.
    pub d_model: usize,

    /// The layer count.
    pub n_layers: usize,

    /// The query head count.
    pub n_heads: usize,

    /// The key/value head count.
    pub n_kv_heads: usize,

    /// The head width.
    pub head_dim: usize,

    /// The dense feed-forward's hidden width: the `SwiGLU` of a config
    /// without [`moe`](Self::moe); unused with one.
    pub d_ff: usize,

    /// The sparse feed-forward every layer has (`transformers`'
    /// `OlmoeConfig`'s experts: a softmax router over them, its top
    /// [`top_k`](LmSparseMoeConfig::top_k) chosen, and their `SwiGLU`s; every
    /// published `OLMoE` weighs each chosen expert by its softmax over all of
    /// them, [`norm_top_k`](LmSparseMoeConfig::norm_top_k) off); `None`, a
    /// dense `SwiGLU` of [`d_ff`](Self::d_ff).
    #[config(default = "None")]
    pub moe: Option<LmSparseMoeConfig>,

    /// The RMS normalization epsilon: every sublayer's norm, the QK-norms
    /// and the final norm (`rms_norm_eps`).
    #[config(default = 1e-5)]
    pub rms_eps: f64,

    /// The rotary embedding's base (`rope_theta`).
    #[config(default = 10000.0)]
    pub rope_theta: f64,

    /// The rotary convention: `transformers`' `rotate_half`.
    #[config(default = "RotaryDirection::Forward")]
    pub rotary_direction: RotaryDirection,

    /// Where the attention's QK-norm applies: over each projection's whole
    /// width, before the split into heads, as `transformers`' `OLMoE`
    /// applies it.
    #[config(default = "QkNormPlacement::Projection")]
    pub qk_norm_placement: QkNormPlacement,

    /// Whether the output head is the embedding (`tie_word_embeddings`);
    /// otherwise it is a linear map of its own.
    #[config(default = false)]
    pub tied_head: bool,

    /// The widening attention's softmax runs in. `transformers` runs it in
    /// f32 for a half model (`softmax(..., dtype=torch.float32)`), which
    /// [`Widening::F32`] keeps; in an f32 model it changes nothing.
    #[config(default = "Widening::F32")]
    pub softmax_widening: Widening,

    /// The dtype the logits leave the model in: f32, as `transformers`
    /// generates from.
    #[config(default = "Some(FloatDType::F32)")]
    pub logits_dtype: Option<FloatDType>,

    /// The positions the KV cache allocates up front: one growth chunk. A
    /// caller that knows a decode's length sizes (and caps) the cache to it.
    #[config(default = 1024)]
    pub kv_cache_pre_size: usize,
}

impl LmDecoderMeta for OlmoeContractConfig {
    fn n_vocab(&self) -> usize {
        self.n_vocab
    }

    fn d_model(&self) -> usize {
        self.d_model
    }

    fn n_layers(&self) -> usize {
        self.n_layers
    }

    fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    fn head_dim(&self) -> usize {
        self.head_dim
    }
}

impl LmContractMeta for OlmoeContractConfig {
    fn tied_head(&self) -> bool {
        self.tied_head
    }

    fn logits_dtype(&self) -> Option<FloatDType> {
        self.logits_dtype
    }

    fn kv_cache_pre_size(&self) -> usize {
        self.kv_cache_pre_size
    }

    fn truncate_layers(
        mut self,
        n: usize,
    ) -> Self {
        self.n_layers = n;
        self
    }
}

/// The cache an `OLMoE` of this config decodes with, before it is built: the
/// built model's, its structure's ([`LmDecoderVariantConfig`]'s): its KV
/// heads, head width and layer count,
/// [`kv_cache_pre_size`](OlmoeContractConfig::kv_cache_pre_size) positions up
/// front, uncapped.
impl KVCacheModel for OlmoeContractConfig {
    fn kv_cache_config(&self) -> KVCacheConfig {
        self.to_structure().kv_cache_config()
    }
}

impl OlmoeContractConfig {
    /// The rotary embedding: every head dimension, in
    /// [`rotary_direction`](Self::rotary_direction), base
    /// [`rope_theta`](Self::rope_theta), unscaled.
    pub fn rotary(&self) -> RotaryEmbeddingConfig {
        RotaryEmbeddingConfig::new(0, self.head_dim)
            .with_base(self.rope_theta)
            .with_direction(self.rotary_direction)
    }

    /// An RMS norm over `n` features (0: the model's, burn's lazy width), at
    /// [`rms_eps`](Self::rms_eps).
    fn rms(
        &self,
        n: usize,
    ) -> BunsenNormalizationConfig {
        BunsenNormalizationConfig::Rms(RmsNormConfig::new(n).with_epsilon(self.rms_eps))
    }

    /// The feed-forward: the [`moe`](Self::moe)'s experts, or a dense
    /// `SwiGLU` of [`d_ff`](Self::d_ff).
    pub fn feed_forward(&self) -> TransformerFeedForwardConfig {
        match &self.moe {
            Some(moe) => moe.feed_forward(self.d_model).into(),
            None => BunsenGatedMlpConfig::new(self.d_model, self.d_ff).into(),
        }
    }

    /// A decoder layer: an RMS norm before each sublayer (pre-norm), the
    /// attention with its QK-norm at
    /// [`qk_norm_placement`](Self::qk_norm_placement), and the
    /// [`feed_forward`](Self::feed_forward).
    pub fn layer(&self) -> CausalDecoderBlockConfig {
        CausalDecoderBlockConfig::new(
            CausalSelfAttentionConfig::new(self.n_heads, self.n_kv_heads, self.d_model)
                .with_head_dim(Some(self.head_dim))
                .with_norm(Some(self.rms(0)))
                .with_qk_norm(self.qk_norm_placement)
                .with_softmax_widening(self.softmax_widening)
                .into(),
            self.feed_forward(),
        )
        .with_norm(self.rms(0))
    }

    /// The decoder stack: `n_layers` layers alike
    /// ([`layer`](Self::layer)), an RMS norm over its output.
    pub fn stack(&self) -> UniformStackConfig {
        UniformStackConfig::new(self.n_layers, self.layer(), self.rms(0), self.rotary())
    }
}

/// The language model: a [plain embedding](LmContractMeta::plain_embedding),
/// the [head](LmContractMeta::lm_head) and
/// [`stack`](OlmoeContractConfig::stack), its KV cache
/// [`kv_cache_pre_size`](OlmoeContractConfig::kv_cache_pre_size) positions up
/// front.
///
/// # Errors
/// Never: an `OLMoE`'s lowering is total.
impl ToStructureConfig for OlmoeContractConfig {
    type Structure = LmDecoderVariantConfig;

    fn try_to_structure(&self) -> BunsenResult<LmDecoderVariantConfig> {
        Ok(
            LmDecoderVariantConfig::new(
                self.plain_embedding(),
                self.lm_head(),
                self.stack().into(),
            )
            .with_kv_cache_pre_size(self.kv_cache_pre_size),
        )
    }
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            norm::BunsenNormalization,
            transformers::{
                attention::csa::CausalSelfAttentionMeta,
                head::LmHeadMeta,
                mixers::TokenMixer,
                mlp::TransformerFeedForward,
                models::language_decoder::LmDecoderModel,
                moe::router::TopKRouterMeta,
            },
        },
        burner::module::ModuleInit,
        errors::testing::ErrorMatcher,
        support::testing::{
            assert_meta,
            cpu_device,
        },
    };

    /// A small `OLMoE`: four query heads to two key/value heads of 6, over a
    /// 16-wide model; eight experts of 10, three per token.
    fn config() -> OlmoeContractConfig {
        OlmoeContractConfig::new(40, 16, 3, 4, 2, 6, 24)
            .with_moe(Some(LmSparseMoeConfig::new(8, 3, 10)))
            .with_rope_theta(500.0)
    }

    /// The width of an RMS QK-norm.
    fn norm_width(norm: Option<&BunsenNormalization>) -> usize {
        match norm {
            Some(BunsenNormalization::Rms(n)) => n.gamma.dims()[0],
            other => panic!("an RMS QK-norm: {other:?}"),
        }
    }

    /// The config's choices reach the model: its meta, every layer's
    /// attention with its QK-norms over each projection's width, rotated at
    /// the config's base, its experts and their router, pre-norm sublayers
    /// alone, a plain embedding and a head of its own.
    #[test]
    #[serial]
    fn test_config_reaches_the_model() {
        let device = cpu_device();
        let config = config();
        let model: LmDecoderModel = config.init(&device);
        assert_meta!([config, model] agree => n_vocab, d_model, n_layers, n_kv_heads, head_dim);
        assert_eq!(config.kv_cache_config(), model.kv_cache_config());
        let stack = &model.decoder.stack;
        assert_eq!(stack.layers.len(), 3);
        for layer in &stack.layers {
            assert!(layer.attn.post.is_none() && layer.mlp.post.is_none());
            match &layer.attn.branch {
                TokenMixer::Attention(attn) => {
                    assert_eq!((attn.n_heads(), attn.n_kv_heads()), (4, 2));
                    assert_eq!(attn.qk_norm, QkNormPlacement::Projection);
                    assert_eq!(norm_width(attn.q_norm.as_ref()), 4 * 6);
                    assert_eq!(norm_width(attn.k_norm.as_ref()), 2 * 6);
                    assert!(attn.output_gate.is_none());
                }
                other => panic!("every layer attends: {other:?}"),
            }
            match &layer.mlp.branch {
                TransformerFeedForward::Moe(moe) => {
                    assert_eq!((moe.router.n_experts(), moe.router.top_k()), (8, 3));
                    assert!(!moe.router.norm_top_k);
                }
                other => panic!("every layer is sparse: {other:?}"),
            }
        }
        let embedding = &model.embedding;
        assert!(embedding.scale.is_none() && embedding.norm.is_none());
        assert!(!model.decoder.head.is_tied());
        let rotary = config.rotary();
        assert_eq!(
            (rotary.base, rotary.direction),
            (500.0, RotaryDirection::Forward)
        );
    }

    /// The QK-norm placement and the rotary convention are the config's:
    /// another placement reaches every layer's attention, another direction
    /// the rotary table.
    #[test]
    #[serial]
    fn test_knobs_reach_the_model() {
        let device = cpu_device();
        let config = config()
            .with_qk_norm_placement(QkNormPlacement::BeforeRope)
            .with_rotary_direction(RotaryDirection::Reverse);
        let model: LmDecoderModel = config.init(&device);
        for layer in &model.decoder.stack.layers {
            match &layer.attn.branch {
                TokenMixer::Attention(attn) => {
                    assert_eq!(attn.qk_norm, QkNormPlacement::BeforeRope)
                }
                other => panic!("every layer attends: {other:?}"),
            }
        }
        assert_eq!(config.rotary().direction, RotaryDirection::Reverse);
    }

    /// Without experts, every layer's feed-forward is a dense `SwiGLU` of
    /// `d_ff`; a slice keeps the first layers, and a slice past the last
    /// layer is `Constraint`.
    #[test]
    #[serial]
    fn test_dense_and_slice() {
        let device = cpu_device();
        let dense: LmDecoderModel = config().with_moe(None).init(&device);
        assert!(
            dense
                .decoder
                .stack
                .layers
                .iter()
                .all(|l| matches!(l.mlp.branch, TransformerFeedForward::Gated(_)))
        );
        let slice = config().first_layers(2);
        assert_eq!(slice.n_layers, 2);
        let model: LmDecoderModel = slice.init(&device);
        assert_eq!(model.decoder.stack.layers.len(), 2);
        ErrorMatcher::constraint()
            .message_contains("n_layers")
            .assert_err(&config().try_first_layers(4));
    }
}
