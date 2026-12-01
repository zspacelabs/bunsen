//! The Llama decoder.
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
            attention::csa::CausalSelfAttentionConfig,
            decoders::{
                causal::CausalDecoderBlockConfig,
                stack::UniformStackConfig,
            },
            embedding::{
                RopeScaling,
                RotaryDirection,
                RotaryEmbeddingConfig,
                TokenEmbeddingConfig,
            },
            head::LmHeadConfig,
            models::language_decoder::{
                LmDecoderMeta,
                LmDecoderVariantConfig,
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

/// The cache a Llama of this geometry decodes with, before it is built: its
/// KV heads, head width and layer count,
/// [`kv_cache_pre_size`](LlamaContractConfig::kv_cache_pre_size) positions up
/// front, uncapped; the built model's
/// ([`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel)'s)
/// is the same.
impl KVCacheModel for LlamaContractConfig {
    fn kv_cache_config(&self) -> KVCacheConfig {
        KVCacheConfig::for_decode(
            self.n_kv_heads(),
            self.kv_cache_pre_size,
            self.head_dim(),
            self.n_layers(),
        )
    }
}

/// Config for [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel):
/// `transformers`' `LlamaConfig`, as far as a decode needs it.
///
/// Its defaults are `LlamaConfig`'s: an RMS epsilon of 1e-6, a rotary base of
/// 1e4 unscaled, and a head of its own.
///
/// Implements [`LmDecoderMeta`].
#[derive(Config, Debug)]
pub struct LlamaContractConfig {
    /// The token count.
    pub n_vocab: usize,

    /// The model width.
    pub d_model: usize,

    /// The layer count.
    pub n_layers: usize,

    /// The query head count.
    pub n_heads: usize,

    /// The key/value head count: [`n_heads`](Self::n_heads) for multi-head
    /// attention (Llama 2 7B and 13B), fewer for grouped-query (Llama 3).
    pub n_kv_heads: usize,

    /// The head width.
    pub head_dim: usize,

    /// The feed-forward hidden width.
    pub d_ff: usize,

    /// The RMS normalization epsilon.
    #[config(default = 1e-6)]
    pub rms_eps: f64,

    /// The rotary embedding's base.
    #[config(default = 10_000.0)]
    pub rope_theta: f64,

    /// The rotary embedding's frequency scaling: none, Llama 3.1's
    /// NTK-by-parts ([`RopeScaling::NtkByParts`]), or another a
    /// `LlamaForCausalLM` may carry (`linear`, `YaRN`).
    #[config(default = "RopeScaling::None")]
    pub rope_scaling: RopeScaling,

    /// Whether the output head is the embedding (`transformers`'
    /// `tie_word_embeddings`, Llama 3.2 1B's and 3B's); otherwise it is a
    /// linear map of its own.
    #[config(default = false)]
    pub tied_head: bool,

    /// The widening attention's softmax runs in. `transformers` runs it in
    /// f32 for a half model (`softmax(..., dtype=torch.float32)`), which
    /// [`Widening::F32`] keeps; in an f32 model it changes nothing.
    #[config(default = "Widening::F32")]
    pub softmax_widening: Widening,

    /// The dtype the logits leave the model in: f32, as `transformers`
    /// generates from (`logits.float()`), whatever the model computes in.
    /// `None` leaves them in the model's dtype.
    #[config(default = "Some(FloatDType::F32)")]
    pub logits_dtype: Option<FloatDType>,

    /// The rotary convention: `transformers`' `rotate_half`.
    #[config(default = "RotaryDirection::Forward")]
    pub rotary_direction: RotaryDirection,

    /// The positions the KV cache allocates up front: one growth chunk.
    /// Llama builds its rotary tables to order, so it has no positional cap
    /// of its own; a caller that knows a decode's length sizes (and caps) the
    /// cache to it.
    #[config(default = 1024)]
    pub kv_cache_pre_size: usize,
}

impl LlamaContractConfig {
    /// The rotary embedding for `seq_len` positions: the base, scaled by
    /// [`rope_scaling`](Self::rope_scaling).
    pub fn rotary(
        &self,
        seq_len: usize,
    ) -> RotaryEmbeddingConfig {
        RotaryEmbeddingConfig::new(seq_len, self.head_dim)
            .with_base(self.rope_theta)
            .with_scaling(self.rope_scaling)
            .with_direction(self.rotary_direction)
    }

    /// The output head: tied to the embedding or a projection of its own
    /// (`tied_head`), with no bias, its logits in `logits_dtype`.
    pub fn head(&self) -> LmHeadConfig {
        LmHeadConfig::new(self.d_model, self.n_vocab)
            .with_tied(self.tied_head)
            .with_logits_dtype(self.logits_dtype)
    }

    /// A decoder layer: RMS norms, multi-head or grouped-query attention with
    /// no QK-norm and no biases, and a `SwiGLU`.
    pub fn layer(&self) -> CausalDecoderBlockConfig {
        CausalDecoderBlockConfig::new(
            CausalSelfAttentionConfig::new(self.n_heads, self.n_kv_heads, self.d_model)
                .with_head_dim(Some(self.head_dim))
                .with_norm(None)
                .with_softmax_widening(self.softmax_widening)
                .into(),
            BunsenGatedMlpConfig::new(self.d_model, self.d_ff).into(),
        )
        .with_norm(self.norm())
    }

    /// The decoder stack: `n_layers` layers alike ([`layer`](Self::layer)),
    /// the final norm, and the rotary embedding.
    pub fn stack(&self) -> UniformStackConfig {
        UniformStackConfig::new(self.n_layers, self.layer(), self.norm(), self.rotary(0))
    }

    /// The model's RMS norm (burn's lazy width).
    fn norm(&self) -> BunsenNormalizationConfig {
        BunsenNormalizationConfig::Rms(RmsNormConfig::new(0).with_epsilon(self.rms_eps))
    }

    /// The token embedding: a plain table, unscaled and unnormalized.
    pub fn embedding(&self) -> TokenEmbeddingConfig {
        TokenEmbeddingConfig::new(self.n_vocab, self.d_model)
    }
}

/// The language model: [`embedding`](LlamaContractConfig::embedding),
/// [`head`](LlamaContractConfig::head) and
/// [`stack`](LlamaContractConfig::stack), its KV cache
/// [`kv_cache_pre_size`](LlamaContractConfig::kv_cache_pre_size) positions
/// up front.
///
/// # Errors
/// Never: a Llama's lowering is total.
impl ToStructureConfig for LlamaContractConfig {
    type Structure = LmDecoderVariantConfig;

    fn try_to_structure(&self) -> BunsenResult<LmDecoderVariantConfig> {
        Ok(
            LmDecoderVariantConfig::new(self.embedding(), self.head(), self.stack().into())
                .with_kv_cache_pre_size(self.kv_cache_pre_size),
        )
    }
}

impl LmDecoderMeta for LlamaContractConfig {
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

#[cfg(test)]
mod tests {
    use burn::{
        Tensor,
        prelude::Int,
        tensor::Tolerance,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::transformers::{
            head::LmHeadMeta,
            mixers::TokenMixerConfig,
            models::language_decoder::{
                LmDecoderModel,
                LmKvForwardHidden,
            },
        },
        burner::module::ModuleInit,
        support::testing::{
            assert_meta,
            cpu_device,
            expect_variant,
        },
    };

    /// A config non-default in every field.
    fn non_default() -> LlamaContractConfig {
        LlamaContractConfig::new(40, 12, 2, 3, 1, 6, 20)
            .with_rms_eps(1e-5)
            .with_rope_theta(500.0)
            .with_rope_scaling(RopeScaling::NtkByParts {
                factor: 8.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_context: 64,
            })
            .with_tied_head(true)
            .with_softmax_widening(Widening::NONE)
            .with_logits_dtype(None)
            .with_rotary_direction(RotaryDirection::Reverse)
            .with_kv_cache_pre_size(64)
    }

    /// A non-default config's cache pre-size, norm epsilon, rotary and head
    /// reach its structure; its attention has no QK-norm and no biases.
    #[test]
    fn test_config_reaches_the_structure() {
        let config = non_default();
        let lm = config.to_structure();
        assert_eq!(lm.kv_cache_pre_size, 64);
        assert_eq!(config.kv_cache_config().seq_len, 64);
        assert!(lm.head.tied);
        assert_eq!(lm.head.logits_dtype, None);
        let rotary = config.rotary(8);
        assert_eq!(
            (rotary.base, rotary.scaling, rotary.direction),
            (500.0, config.rope_scaling, RotaryDirection::Reverse)
        );
        let layer = config.layer();
        expect_variant!(
            let TokenMixerConfig::Attention(attn) = &layer.attn,
            "an attention layer",
        );
        assert!(attn.norm.is_none(), "no QK-norm");
        assert!(!attn.qkv_bias && !attn.output_bias, "no biases");
        assert_eq!(attn.softmax_widening, Widening::NONE);
        expect_variant!(
            let BunsenNormalizationConfig::Rms(norm) = &layer.norm,
            "an RMS layer norm",
        );
        assert_eq!(norm.epsilon, 1e-5);
    }

    /// The config and the model built from it answer the meta alike; the
    /// model has the config's widths, and its head is its own by default.
    #[test]
    #[serial]
    fn test_the_model_answers_the_configs_meta() {
        let config = LlamaContractConfig::new(40, 12, 2, 3, 1, 6, 20);
        let model: LmDecoderModel = config.init(&cpu_device());
        assert_meta!([config, model] agree => n_vocab, d_model, n_layers, n_kv_heads, head_dim);
        assert_eq!(
            model.decoder.stack.layers[0]
                .attn
                .branch
                .attention()
                .c_q
                .weight
                .dims(),
            [12, 18]
        );
        assert!(!model.decoder.head.is_tied(), "its own head by default");
    }

    /// A cached decode's hidden states, in two chunks, are the uncached
    /// forward's.
    #[test]
    #[serial]
    fn test_a_cached_decode_is_the_forward() {
        let device = cpu_device();
        let model: LmDecoderModel = non_default().init(&device);
        let tokens = Tensor::<2, Int>::from_data([[1, 5, 7, 2, 9]], &device);
        let embeds = model.embed(tokens);
        let r_emb = model.rotary(8, &device);
        let whole = model.forward_hidden(embeds.clone(), &r_emb, None);
        let mut cache = model.kv_cache_config().with_seq_len(8).init(&device);
        let head =
            model.forward_hidden(embeds.clone().slice_dim(1, 0..3), &r_emb, Some(&mut cache));
        let tail = model.forward_hidden(embeds.slice_dim(1, 3..5), &r_emb, Some(&mut cache));
        let stepped = Tensor::cat(vec![head, tail], 1);
        stepped
            .to_data_as::<f32>()
            .assert_approx_eq::<f32>(&whole.to_data_as::<f32>(), Tolerance::rel_abs(1e-4, 1e-5));
    }
}
