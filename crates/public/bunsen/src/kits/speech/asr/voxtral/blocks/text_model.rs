//! The Voxtral Realtime text model.
use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::norm::RmsNormConfig,
    tensor::{
        Device,
        FloatDType,
    },
};

use crate::{
    blocks::{
        mlp::BunsenGatedMlpConfig,
        norm::BunsenNormalizationConfig,
        transformers::{
            attention::csa::CausalSelfAttentionConfig,
            conditioning::AdaptiveScaleConfig,
            decoders::{
                causal::CausalDecoderBlockConfig,
                stack::{
                    DecoderStackSides,
                    UniformStackConfig,
                },
            },
            embedding::{
                RotaryDirection,
                RotaryEmbeddingConfig,
                RotarySet,
            },
            models::language_decoder::{
                LmContractMeta,
                LmDecoderHolder,
                LmDecoderMeta,
                LmDecoderModel,
                LmDecoderVariantConfig,
            },
        },
    },
    burner::module::ToStructureConfig,
    errors::BunsenResult,
    ops::{
        embedding::TimestepEmbeddingConfig,
        transformers::attention::{
            KVCache,
            KVCacheConfig,
            KVCacheModel,
        },
    },
};

/// The bottleneck of each layer's delay conditioning
/// (`transformers`' `ada_rms_norm`, fixed at 32).
pub const VOXTRAL_ADA_HIDDEN: usize = 32;

/// The base of the delay's sinusoidal embedding.
pub const VOXTRAL_TIME_THETA: f32 = 10_000.0;

/// The cache a Voxtral text model of this config decodes with, before it is
/// built: the built model's, its structure's ([`LmDecoderVariantConfig`]'s):
/// its KV heads, head width and layer count, each layer keeping only the
/// [`sliding_window`](VoxtralTextConfig::sliding_window),
/// [`kv_cache_pre_size`](VoxtralTextConfig::kv_cache_pre_size) positions up
/// front.
impl KVCacheModel for VoxtralTextConfig {
    fn kv_cache_config(&self) -> KVCacheConfig {
        self.to_structure().kv_cache_config()
    }
}

/// Config for [`VoxtralTextModel`]: `transformers`'
/// `VoxtralRealtimeTextConfig`.
///
/// Implements [`LmDecoderMeta`] and [`LmContractMeta`].
#[derive(Config, Debug)]
pub struct VoxtralTextConfig {
    /// The token count.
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

    /// The feed-forward hidden width.
    pub d_ff: usize,

    /// The RMS normalization epsilon.
    #[config(default = 1e-5)]
    pub rms_eps: f64,

    /// The rotary embedding's base.
    #[config(default = 1_000_000.0)]
    pub rope_theta: f64,

    /// The attention window, in positions; `None` attends to the whole past.
    #[config(default = "Some(8192)")]
    pub sliding_window: Option<usize>,

    /// The positions the KV cache allocates up front: 80 s of decoder
    /// positions. A caller that knows a decode's length sizes (and caps) the
    /// cache to it.
    #[config(default = 1024)]
    pub kv_cache_pre_size: usize,
}

impl VoxtralTextConfig {
    /// The attention window, in positions, if any.
    pub fn sliding_window(&self) -> Option<usize> {
        self.sliding_window
    }

    /// The decoder stack: `n_layers` alike, each RMS norms, grouped-query
    /// attention with a window and no QK-norm, a `SwiGLU`, and an
    /// [`AdaptiveScale`](crate::blocks::transformers::conditioning::AdaptiveScale)
    /// on the feed-forward's input.
    pub fn stack(&self) -> UniformStackConfig {
        let norm = BunsenNormalizationConfig::Rms(RmsNormConfig::new(0).with_epsilon(self.rms_eps));
        UniformStackConfig::new(
            self.n_layers,
            CausalDecoderBlockConfig::new(
                CausalSelfAttentionConfig::new(self.n_heads, self.n_kv_heads, self.d_model)
                    .with_head_dim(Some(self.head_dim))
                    .with_norm(None)
                    .with_sliding_window(self.sliding_window)
                    // As `transformers`' eager attention: the softmax in f32.
                    .with_softmax_widening(crate::burner::tensor::Widening::F32)
                    .into(),
                BunsenGatedMlpConfig::new(self.d_model, self.d_ff).into(),
            )
            .with_norm(norm.clone())
            .with_mlp_scale(Some(AdaptiveScaleConfig::new(
                self.d_model,
                VOXTRAL_ADA_HIDDEN,
            ))),
            norm,
            RotaryEmbeddingConfig::new(0, self.head_dim)
                .with_base(self.rope_theta)
                .with_direction(RotaryDirection::Forward),
        )
    }
}

impl LmDecoderMeta for VoxtralTextConfig {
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

impl LmContractMeta for VoxtralTextConfig {
    /// Always: the head is the embedding.
    fn tied_head(&self) -> bool {
        true
    }

    /// `None`: the logits leave in the model's dtype.
    fn logits_dtype(&self) -> Option<FloatDType> {
        None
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

/// The language model: a [plain embedding](LmContractMeta::plain_embedding),
/// the [head](LmContractMeta::lm_head) tied to it, and
/// [`stack`](VoxtralTextConfig::stack); its KV cache
/// [`kv_cache_pre_size`](VoxtralTextConfig::kv_cache_pre_size) positions up
/// front.
///
/// # Errors
/// Never: a Voxtral text model's lowering is total.
impl ToStructureConfig for VoxtralTextConfig {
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

/// Voxtral Realtime's text model: Mistral's decoder (`Ministral-3`), each
/// layer told the transcription delay, with its head tied to its embedding.
///
/// An [`LmDecoderModel`] whose stack ([`VoxtralTextConfig::stack`]) is
/// pre-norm RMS, grouped-query causal self-attention with rotary embeddings
/// and a sliding window, no biases and no QK-norm, a `SwiGLU`; and an
/// [`AdaptiveScale`](crate::blocks::transformers::conditioning::AdaptiveScale)
/// on each feed-forward's input, conditioned on the delay's sinusoidal
/// embedding ([`delay_condition`](Self::delay_condition)).
///
/// An [`LmDecoderHolder`], not a wrapper: its forward
/// ([`forward_hidden`](Self::forward_hidden)) takes the delay's condition
/// beside the stack's inputs. The forward-free API
/// ([`LmDecoderOps`](crate::blocks::transformers::models::language_decoder::LmDecoderOps):
/// the embedding, the head, the rotary tables), its meta and its KV cache
/// come through the holder's blanket impls;
/// [`voxtral_realtime_rekey`](crate::kits::speech::asr::voxtral::interop::transformers::voxtral_realtime_rekey)
/// maps the checkpoint's names onto its language model, `lm`.
///
/// Built by [`VoxtralTextConfig`].
/// Implements [`LmDecoderMeta`].
#[derive(Module, Debug)]
pub struct VoxtralTextModel {
    /// The language model.
    pub lm: LmDecoderModel,
}

impl LmDecoderHolder for VoxtralTextModel {
    fn lm(&self) -> &LmDecoderModel {
        &self.lm
    }

    fn lm_mut(&mut self) -> &mut LmDecoderModel {
        &mut self.lm
    }

    fn from_lm(lm: LmDecoderModel) -> Self {
        Self { lm }
    }
}

impl VoxtralTextModel {
    /// The attention window, in positions, if any.
    pub fn sliding_window(&self) -> Option<usize> {
        self.lm.decoder.stack.layers[0]
            .attn
            .branch
            .attention()
            .sliding_window
    }

    /// The condition every layer is told a delay of `delay_tokens` decoder
    /// positions by: its sinusoidal embedding
    /// (the default [`TimestepEmbeddingConfig`] at [`VOXTRAL_TIME_THETA`]).
    ///
    /// # Returns
    /// `[1, 1, d_model]`.
    pub fn delay_condition(
        &self,
        delay_tokens: usize,
        device: &Device,
    ) -> Tensor<3> {
        TimestepEmbeddingConfig::new(self.d_model())
            .with_theta(f64::from(VOXTRAL_TIME_THETA))
            .embed(delay_tokens as f32, device)
            .reshape([1, 1, self.d_model()])
    }

    /// Runs the decoder over input embeddings at positions
    /// `start..start + seq`, through the cache when there is one.
    ///
    /// # Arguments
    /// * `embeds` - `[batch, seq, d_model]`: each position's token embedding
    ///   plus its audio embedding.
    /// * `r_emb` - a rotary embedding covering `start + seq` positions.
    /// * `cond` - the `[1, 1, d_model]`
    ///   [`delay_condition`](Self::delay_condition).
    /// * `kv_cache` - the cache, at position `start`; `None` means `start` is 0
    ///   and nothing is kept.
    ///
    /// # Returns
    /// `[batch, seq, d_model]`, normalized: the head's input.
    pub fn forward_hidden(
        &self,
        embeds: Tensor<3>,
        r_emb: &RotarySet,
        cond: &Tensor<3>,
        kv_cache: Option<&mut KVCache>,
    ) -> Tensor<3> {
        self.lm.decoder.stack.forward_with(
            embeds,
            r_emb,
            kv_cache,
            DecoderStackSides {
                cond: Some(cond.clone()),
                ..Default::default()
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use burn::prelude::Int;
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::transformers::models::language_decoder::LmDecoderOps,
        burner::module::ModuleInit,
        support::testing::{
            ROUNDING,
            assert_meta,
            assert_tensors_close,
            cpu_device,
        },
    };

    /// A text config non-default in every field.
    fn toy_config() -> VoxtralTextConfig {
        VoxtralTextConfig::new(40, 12, 2, 3, 1, 6, 20)
            .with_rms_eps(1e-6)
            .with_rope_theta(500.0)
            .with_sliding_window(Some(3))
    }

    /// A config non-default in every field, and the model built from it,
    /// answer the meta alike, and the model carries its rotary base, norm
    /// epsilon, delay scaling and cache sizing.
    #[test]
    #[serial]
    fn test_meta() {
        let config = toy_config();
        let device = cpu_device();
        let model: VoxtralTextModel = config.init(&device);
        assert_meta!([config, model] agree =>
            n_vocab,
            d_model,
            n_layers,
            n_kv_heads,
            head_dim,
            sliding_window,
        );
        assert_eq!(model.lm.decoder.stack.rotary.base, config.rope_theta);
        assert_eq!(model.lm.decoder.stack.norm.epsilon(), Some(1e-6));
        assert!(model.lm.decoder.stack.layers[0].mlp_scale.is_some());
        assert_eq!(model.kv_cache_config().seq_len, 1024, "80 s of positions");
        assert_eq!(config.kv_cache_config(), model.kv_cache_config());
        let sized: VoxtralTextModel = config.clone().with_kv_cache_pre_size(64).init(&device);
        assert_eq!(sized.kv_cache_config().seq_len, 64);
    }

    /// A cached decode's hidden states are the uncached forward's, past the
    /// window too.
    #[test]
    #[serial]
    fn test_cache_matches_the_uncached_forward() {
        let device = cpu_device();
        let model: VoxtralTextModel = toy_config().init(&device);

        let tokens = Tensor::<2, Int>::from_data([[1, 5, 7, 2, 9, 3]], &device);
        let embeds = model.embed(tokens);
        let r_emb = model.rotary(8, &device);
        let cond = model.delay_condition(6, &device);
        let whole = model.forward_hidden(embeds.clone(), &r_emb, &cond, None);
        let mut cache = model.kv_cache_config().with_seq_len(8).init(&device);
        let head = model.forward_hidden(
            embeds.clone().slice_dim(1, 0..4),
            &r_emb,
            &cond,
            Some(&mut cache),
        );
        let tail = model.forward_hidden(embeds.slice_dim(1, 4..6), &r_emb, &cond, Some(&mut cache));
        assert_tensors_close(&Tensor::cat(vec![head, tail], 1), &whole, ROUNDING);
        assert_eq!(model.logits(whole).dims(), [1, 6, 40]);
        assert_eq!(cond.dims(), [1, 1, 12]);
    }
}
