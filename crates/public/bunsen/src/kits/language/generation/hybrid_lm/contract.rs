//! The hybrid linear/full-attention decoder's contract.
use burn::{
    config::Config,
    nn::norm::RmsNormConfig,
    tensor::FloatDType,
};

use crate::{
    blocks::{
        mlp::BunsenGatedMlpConfig,
        norm::{
            BunsenNormalizationConfig,
            GatedNormConfig,
        },
        transformers::{
            attention::csa::{
                AttentionOutputGate,
                CausalSelfAttentionConfig,
                QkNormPlacement,
            },
            decoders::{
                causal::CausalDecoderBlockConfig,
                stack::PatternedStackConfig,
            },
            embedding::{
                EmbeddingScaleOrder,
                RotaryDirection,
                RotaryEmbeddingConfig,
                TokenEmbeddingConfig,
            },
            mixers::{
                GatedDeltaNetConfig,
                HybridMixerKind,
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
/// a decoder-only language model of linear-attention and full-attention
/// layers, as far as a decode needs it.
///
/// A hybrid stack: most layers are linear attention (a gated `DeltaNet`), and
/// some, as [`layer_kinds`](Self::layer_kinds) says, full attention with a
/// per-head QK-norm and a gate on its output. Every layer has a `SwiGLU`, or
/// the [`moe`](Self::moe)'s sparse mixture of experts, each sublayer after an
/// RMS norm, and also before one with [`post_norms`](Self::post_norms)
/// (peri-norm). The embedding is a table, scaled
/// ([`embed_scale`](Self::embed_scale)) and normalized
/// ([`embed_norm_eps`](Self::embed_norm_eps)) when the config says; the head
/// the embedding or a projection of its own ([`tied_head`](Self::tied_head)).
///
/// Its defaults are `transformers`' `Qwen3_5TextConfig`'s: a sigmoid gate
/// per output value, a rotary embedding over a quarter of each head, every
/// fourth layer full, `1 + w` norms
/// ([`zero_centered_norms`](Self::zero_centered_norms)), a plain embedding,
/// and the `DeltaNet`'s write strength unscaled. `OlmicroConfig` gates each
/// output channel from a projection of its own, rotates nothing (`NoPE`,
/// [`partial_rotary_factor`](Self::partial_rotary_factor) 0), doubles the
/// write strength ([`beta_scale`](Self::beta_scale)), gives the `DeltaNet`'s
/// gated norm an epsilon of its own ([`linear_norm_eps`](Self::linear_norm_eps)),
/// scales and normalizes the embedding, and puts an RMS norm after every
/// sublayer too.
///
/// Implements [`LmDecoderMeta`] and [`LmContractMeta`].
#[derive(Config, Debug)]
pub struct HybridLmContractConfig {
    /// The token count: the embedding's rows, which may exceed the
    /// tokenizer's ids.
    pub n_vocab: usize,

    /// The model width.
    pub d_model: usize,

    /// The layer count.
    pub n_layers: usize,

    /// The full-attention layers' query head count.
    pub n_heads: usize,

    /// The full-attention layers' key/value head count.
    pub n_kv_heads: usize,

    /// The full-attention layers' head width.
    pub head_dim: usize,

    /// The dense feed-forward's hidden width: every layer's `SwiGLU`; unused
    /// with [`moe`](Self::moe).
    pub d_ff: usize,

    /// The linear-attention layers' query and key heads.
    pub linear_key_heads: usize,

    /// The linear-attention layers' value heads, a multiple of the key heads.
    pub linear_value_heads: usize,

    /// The linear-attention layers' query and key head width.
    pub linear_key_dim: usize,

    /// The linear-attention layers' value head width.
    pub linear_value_dim: usize,

    /// The linear-attention layers' convolution taps.
    #[config(default = 4)]
    pub linear_conv_kernel: usize,

    /// The linear-attention layers' write strength's scale, after its
    /// sigmoid ([`GatedDeltaNetConfig::beta_scale`]): 1, or 2 for a
    /// `DeltaNet` that allows negative eigenvalues (`OlmicroConfig`'s
    /// `linear_allow_neg_eigval`).
    #[config(default = 1.0)]
    pub beta_scale: f64,

    /// The linear-attention layers' gated output norm's epsilon; `None`,
    /// [`rms_eps`](Self::rms_eps). Olmicro's is FLA's fused gated norm's
    /// default, 1e-5, whatever its `rms_norm_eps`.
    #[config(default = "None")]
    pub linear_norm_eps: Option<f64>,

    /// The RMS normalization epsilon: every sublayer's norm, the QK-norms,
    /// the final norm, and the linear-attention layers' gated norm unless
    /// [`linear_norm_eps`](Self::linear_norm_eps) says.
    #[config(default = 1e-6)]
    pub rms_eps: f64,

    /// The embedding's scale, applied before any norm, unrounded
    /// ([`EmbeddingScaleOrder::BeforeNorm`]); `None`, unscaled.
    #[config(default = "None")]
    pub embed_scale: Option<f64>,

    /// The epsilon of the embedding's RMS norm, with a gain, after its
    /// [`embed_scale`](Self::embed_scale) (`OlmicroConfig`'s
    /// `embedding_norm_eps`); `None`, no embedding norm.
    #[config(default = "None")]
    pub embed_norm_eps: Option<f64>,

    /// The rotary embedding's base.
    #[config(default = 10_000_000.0)]
    pub rope_theta: f64,

    /// The share of each head the rotary embedding rotates, from its first
    /// dimension: `rotary_dim = head_dim · partial_rotary_factor`. 0 rotates
    /// nothing: the full attention has no positional encoding (`NoPE`), and
    /// the rotary's base and direction are unused.
    #[config(default = 0.25)]
    pub partial_rotary_factor: f64,

    /// The full-attention layers' output gate (`attn_output_gate`):
    /// Qwen3.5's elementwise sigmoid gate, from the query projection;
    /// Olmicro's is [`ElementwiseProjected`](AttentionOutputGate::ElementwiseProjected).
    /// `None`, ungated.
    #[config(default = "Some(AttentionOutputGate::Elementwise)")]
    pub attn_output_gate: Option<AttentionOutputGate>,

    /// Each layer's mixer; empty, `transformers`' `Qwen3_5TextConfig`
    /// default, every
    /// [`full_attention_interval`](Self::full_attention_interval)-th layer
    /// full ([`every_nth_full`](Self::every_nth_full)).
    #[config(default = "Vec::new()")]
    pub layer_kinds: Vec<HybridMixerKind>,

    /// Every how many layers one is full when
    /// [`layer_kinds`](Self::layer_kinds) is empty (`transformers`'
    /// `full_attention_interval`).
    #[config(default = 4)]
    pub full_attention_interval: usize,

    /// Whether the `1 + w` norms (each sublayer's, the QK-norms and the
    /// final norm) store their gain as `w`, as Qwen3.5's do; a checkpoint's
    /// loader then loads `1 + w`. The model applies every gain as loaded, so
    /// this is the loader's, not the structure's. The `DeltaNet`'s gated norm
    /// stores its gain as it is applied either way.
    #[config(default = true)]
    pub zero_centered_norms: bool,

    /// The rotary convention: `transformers`' `rotate_half`.
    #[config(default = "RotaryDirection::Forward")]
    pub rotary_direction: RotaryDirection,

    /// Where the full-attention layers' QK-norm applies: before the rotary
    /// embedding, as `transformers`' Qwen3.5 applies it. Under `NoPE` every
    /// placement but [`Projection`](QkNormPlacement::Projection) is one.
    #[config(default = "QkNormPlacement::BeforeRope")]
    pub qk_norm_placement: QkNormPlacement,

    /// Whether every sublayer also has an RMS norm over its output, inside
    /// the residual (peri-norm, Olmicro's); otherwise only the one before it.
    #[config(default = false)]
    pub post_norms: bool,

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
    /// generates from, whatever the model computes in. `None` leaves them in
    /// the model's dtype.
    #[config(default = "Some(FloatDType::F32)")]
    pub logits_dtype: Option<FloatDType>,

    /// The experts (`transformers`' `Qwen3_5MoeTextConfig`'s fields beyond
    /// a dense Qwen3.5's), every layer's feed-forward; a Qwen3.5-MoE's
    /// renormalize the chosen experts' weights
    /// ([`norm_top_k`](LmSparseMoeConfig::norm_top_k)) and have a shared
    /// expert ([`d_shared`](LmSparseMoeConfig::d_shared)). `None`, a dense
    /// model (its `SwiGLU` [`d_ff`](Self::d_ff) wide).
    #[config(default = "None")]
    pub moe: Option<LmSparseMoeConfig>,

    /// The positions the KV cache allocates up front: one growth chunk. A
    /// caller that knows a decode's length sizes (and caps) the cache to it.
    #[config(default = 1024)]
    pub kv_cache_pre_size: usize,
}

impl LmDecoderMeta for HybridLmContractConfig {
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

impl LmContractMeta for HybridLmContractConfig {
    fn tied_head(&self) -> bool {
        self.tied_head
    }

    fn logits_dtype(&self) -> Option<FloatDType> {
        self.logits_dtype
    }

    fn kv_cache_pre_size(&self) -> usize {
        self.kv_cache_pre_size
    }

    /// The first `n` layers, their kinds stated.
    fn truncate_layers(
        mut self,
        n: usize,
    ) -> Self {
        let kinds: Vec<HybridMixerKind> = (0..n).map(|i| self.layer_kind(i)).collect();
        self.n_layers = n;
        self.layer_kinds = kinds;
        self
    }
}

/// The cache a model of this config decodes with, before it is built: the
/// built model's, its structure's ([`LmDecoderVariantConfig`]'s): its
/// full-attention layers',
/// [`kv_cache_pre_size`](HybridLmContractConfig::kv_cache_pre_size) positions
/// up front, uncapped.
///
/// # Panics
/// If the config does not lower ([`try_stack`](HybridLmContractConfig::try_stack)'s
/// errors).
impl KVCacheModel for HybridLmContractConfig {
    fn kv_cache_config(&self) -> KVCacheConfig {
        self.to_structure().kv_cache_config()
    }
}

impl HybridLmContractConfig {
    /// This config with its [`layer_kinds`](Self::layer_kinds) stated:
    /// every [`full_attention_interval`](Self::full_attention_interval)-th
    /// layer full.
    pub fn with_every_nth_full(self) -> Self {
        let kinds = Self::every_nth_full(self.n_layers, self.full_attention_interval);
        self.with_layer_kinds(kinds)
    }

    /// `n` layers, every `interval`-th full and the rest linear:
    /// `transformers`' pattern from `full_attention_interval`.
    pub fn every_nth_full(
        n: usize,
        interval: usize,
    ) -> Vec<HybridMixerKind> {
        (0..n)
            .map(|i| {
                if (i + 1).is_multiple_of(interval) {
                    HybridMixerKind::Full
                } else {
                    HybridMixerKind::Linear
                }
            })
            .collect()
    }

    /// Layer `i`'s mixer.
    pub fn layer_kind(
        &self,
        i: usize,
    ) -> HybridMixerKind {
        match self.layer_kinds.get(i) {
            Some(kind) => *kind,
            None if (i + 1).is_multiple_of(self.full_attention_interval) => HybridMixerKind::Full,
            None => HybridMixerKind::Linear,
        }
    }

    /// Each layer's mixer: [`layer_kinds`](Self::layer_kinds), or without
    /// them [`every_nth_full`](Self::every_nth_full) at
    /// [`full_attention_interval`](Self::full_attention_interval).
    pub fn kinds(&self) -> Vec<HybridMixerKind> {
        if self.layer_kinds.is_empty() {
            Self::every_nth_full(self.n_layers, self.full_attention_interval)
        } else {
            self.layer_kinds.clone()
        }
    }

    /// The head dimensions the rotary embedding rotates:
    /// `head_dim · partial_rotary_factor`, rounded down as `transformers`
    /// rounds it.
    pub fn rotary_dim(&self) -> usize {
        (self.head_dim as f64 * self.partial_rotary_factor) as usize
    }

    /// The rotary embedding: over the first [`rotary_dim`](Self::rotary_dim)
    /// dimensions of each head, in [`rotary_direction`](Self::rotary_direction);
    /// with none to rotate, [`unrotated`](RotaryEmbeddingConfig::unrotated)
    /// (`NoPE`).
    pub fn rotary(&self) -> RotaryEmbeddingConfig {
        match self.rotary_dim() {
            0 => RotaryEmbeddingConfig::unrotated(self.head_dim),
            rotary_dim => RotaryEmbeddingConfig::new(0, self.head_dim)
                .with_base(self.rope_theta)
                .with_rotary_dim(Some(rotary_dim))
                .with_direction(self.rotary_direction),
        }
    }

    /// The token embedding: a table, its rows scaled by
    /// [`embed_scale`](Self::embed_scale), then RMS-normalized with a gain
    /// at [`embed_norm_eps`](Self::embed_norm_eps), each where the config
    /// has it.
    pub fn embedding(&self) -> TokenEmbeddingConfig {
        let embedding = self
            .plain_embedding()
            .with_norm(self.embed_norm_eps.map(|eps| self.rms(0, eps)));
        match self.embed_scale {
            Some(scale) => embedding
                .with_scale(Some(scale))
                .with_scale_order(EmbeddingScaleOrder::BeforeNorm),
            None => embedding,
        }
    }

    /// An RMS norm of width `n` (0: the model's, burn's lazy width), at
    /// `eps`.
    fn rms(
        &self,
        n: usize,
        eps: f64,
    ) -> BunsenNormalizationConfig {
        BunsenNormalizationConfig::Rms(RmsNormConfig::new(n).with_epsilon(eps))
    }

    /// A layer of `kind`: its mixer, then a `SwiGLU` (or the
    /// [`moe`](Self::moe)'s mixture of experts), each after an RMS norm, and
    /// before another with [`post_norms`](Self::post_norms).
    fn layer(
        &self,
        kind: HybridMixerKind,
    ) -> CausalDecoderBlockConfig {
        let mixer = match kind {
            HybridMixerKind::Full => {
                CausalSelfAttentionConfig::new(self.n_heads, self.n_kv_heads, self.d_model)
                    .with_head_dim(Some(self.head_dim))
                    .with_norm(Some(self.rms(self.head_dim, self.rms_eps)))
                    .with_qk_norm(self.qk_norm_placement)
                    .with_output_gate(self.attn_output_gate)
                    .with_softmax_widening(self.softmax_widening)
                    .into()
            }
            HybridMixerKind::Linear => GatedDeltaNetConfig::new(
                self.d_model,
                self.linear_key_heads,
                self.linear_value_heads,
                self.linear_key_dim,
                self.linear_value_dim,
            )
            .with_conv_kernel(self.linear_conv_kernel)
            .with_norm(GatedNormConfig::rms(
                0,
                self.linear_norm_eps.unwrap_or(self.rms_eps),
            ))
            .with_beta_scale(self.beta_scale)
            .into(),
        };
        let ffn: TransformerFeedForwardConfig = match &self.moe {
            Some(moe) => moe.feed_forward(self.d_model).into(),
            None => BunsenGatedMlpConfig::new(self.d_model, self.d_ff).into(),
        };
        CausalDecoderBlockConfig::new(mixer, ffn)
            .with_norm(self.rms(0, self.rms_eps))
            .with_post_norms(self.post_norms)
    }

    /// The decoder stack: a [hybrid](PatternedStackConfig::try_hybrid) of
    /// full and linear layers, each layer's by [`kinds`](Self::kinds),
    /// sharing one rotary table (the linear layers take none); an RMS norm
    /// over its output.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`](crate::errors::ConstraintError) cause, for
    /// `layer_kinds` of another length than the layers.
    pub fn try_stack(&self) -> BunsenResult<PatternedStackConfig> {
        PatternedStackConfig::try_hybrid(
            "HybridLmContractConfig",
            &self.kinds(),
            self.n_layers,
            self.layer(HybridMixerKind::Full),
            self.layer(HybridMixerKind::Linear),
            self.rms(0, self.rms_eps),
            self.rotary(),
        )
    }
}

/// The language model: [`embedding`](HybridLmContractConfig::embedding),
/// the [head](LmContractMeta::lm_head) and
/// [`try_stack`](HybridLmContractConfig::try_stack), its KV cache
/// [`kv_cache_pre_size`](HybridLmContractConfig::kv_cache_pre_size) positions
/// up front.
///
/// # Errors
/// As [`try_stack`](HybridLmContractConfig::try_stack).
impl ToStructureConfig for HybridLmContractConfig {
    type Structure = LmDecoderVariantConfig;

    fn try_to_structure(&self) -> BunsenResult<LmDecoderVariantConfig> {
        Ok(
            LmDecoderVariantConfig::new(self.embedding(), self.lm_head(), self.try_stack()?.into())
                .with_kv_cache_pre_size(self.kv_cache_pre_size),
        )
    }
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::transformers::{
            attention::csa::CausalSelfAttentionMeta,
            decoders::stack::DecoderStackMeta,
            mixers::{
                GatedDeltaNetMeta,
                TokenMixer,
                TokenMixerConfig,
            },
            mlp::TransformerFeedForward,
            models::language_decoder::LmDecoderModel,
        },
        burner::module::ModuleInit,
        errors::testing::ErrorMatcher,
        support::testing::{
            assert_config_eq,
            cpu_device,
        },
    };

    /// A `DeltaNet` config's gated norm's epsilon.
    fn gated_norm_eps(net: &GatedDeltaNetConfig) -> f64 {
        match &net.norm.norm {
            BunsenNormalizationConfig::Rms(rms) => rms.epsilon,
            other => panic!("the gated norm is an RMS norm: {other:?}"),
        }
    }

    /// A small hybrid: four layers, linear and full alternating; four query
    /// heads to two key/value heads of 8 over a 16-wide model; two linear
    /// key heads to four value heads.
    fn config() -> HybridLmContractConfig {
        HybridLmContractConfig::new(40, 16, 4, 4, 2, 8, 24, 2, 4, 4, 3)
            .with_partial_rotary_factor(0.5)
            .with_layer_kinds(vec![
                HybridMixerKind::Linear,
                HybridMixerKind::Full,
                HybridMixerKind::Linear,
                HybridMixerKind::Full,
            ])
    }

    /// [`config`] with Olmicro's policy: a projected gate, `NoPE`, a doubled
    /// write strength, the gated norm's own epsilon, a scaled and normalized
    /// embedding, peri-norms, and gains as stored.
    fn olmicro_style() -> HybridLmContractConfig {
        config()
            .with_partial_rotary_factor(0.0)
            .with_attn_output_gate(Some(AttentionOutputGate::ElementwiseProjected))
            .with_beta_scale(2.0)
            .with_linear_norm_eps(Some(1e-5))
            .with_embed_scale(Some(4.0))
            .with_embed_norm_eps(Some(1e-3))
            .with_post_norms(true)
            .with_zero_centered_norms(false)
    }

    /// The defaults are `Qwen3_5TextConfig`'s: an elementwise gate, a
    /// rotary base of 1e7 over a quarter of each head before which the
    /// QK-norm applies, every fourth layer full, `1 + w` norms, and none of
    /// Olmicro's policy: a plain embedding, the write strength unscaled, the
    /// gated norm at the RMS epsilon, no peri-norms.
    #[test]
    fn test_defaults_are_qwen3_5s() {
        let config = HybridLmContractConfig::new(40, 16, 8, 4, 2, 8, 24, 2, 4, 4, 3);
        assert_eq!(config.rms_eps, 1e-6);
        assert_eq!(config.rope_theta, 1e7);
        assert_eq!(config.partial_rotary_factor, 0.25);
        assert_eq!(config.rotary_dim(), 2);
        assert_eq!(
            config.attn_output_gate,
            Some(AttentionOutputGate::Elementwise)
        );
        assert_eq!(config.qk_norm_placement, QkNormPlacement::BeforeRope);
        assert_eq!(config.full_attention_interval, 4);
        assert!(config.zero_centered_norms);
        assert_eq!(config.beta_scale, 1.0);
        assert_eq!(
            (
                config.linear_norm_eps,
                config.embed_scale,
                config.embed_norm_eps
            ),
            (None, None, None)
        );
        assert!(!config.post_norms && !config.tied_head);
        assert!(config.moe.is_none());
        assert_eq!(config.linear_conv_kernel, 4);
        assert_eq!(config.kv_cache_pre_size, 1024);
        assert_config_eq("embedding", &config.embedding(), &config.plain_embedding());

        let structure = config.to_structure().to_structure();
        for layer in &structure.decoder.stack.layers {
            assert!(!layer.post_norms, "no peri-norms");
            if let TokenMixerConfig::GatedDeltaNet(net) = &layer.attn {
                assert_eq!(net.beta_scale, 1.0);
                assert_eq!(gated_norm_eps(net), 1e-6, "the gated norm at rms_eps");
            }
        }
    }

    /// The config's choices reach the model: its meta, each layer's mixer,
    /// the gated attention, the partial rotary, the `DeltaNet`'s geometry.
    #[test]
    #[serial]
    fn test_config_reaches_the_model() {
        let device = cpu_device();
        let config = config();
        assert_eq!(config.rotary_dim(), 4);
        let model: LmDecoderModel = config.init(&device);
        assert_eq!(model.n_vocab(), 40);
        assert_eq!(model.d_model(), 16);
        assert_eq!(model.n_layers(), 4);
        assert_eq!(model.n_kv_heads(), 2);
        assert_eq!(model.head_dim(), 8);
        assert_eq!(
            model.decoder.stack.layer_attends(),
            [false, true, false, true],
            "the layer kinds"
        );
        match &model.decoder.stack.layers[1].attn.branch {
            TokenMixer::Attention(attn) => {
                assert!(
                    attn.output_gate == Some(AttentionOutputGate::Elementwise)
                        && attn.q_norm.is_some()
                );
                assert_eq!(attn.n_heads(), 4);
            }
            other => panic!("a full layer attends: {other:?}"),
        }
        match &model.decoder.stack.layers[0].attn.branch {
            TokenMixer::GatedDeltaNet(net) => {
                assert_eq!(
                    (
                        net.n_key_heads(),
                        net.n_value_heads(),
                        net.key_dim(),
                        net.value_dim()
                    ),
                    (2, 4, 4, 3)
                );
            }
            other => panic!("a linear layer is a DeltaNet: {other:?}"),
        }
        assert!(model.embedding.norm.is_none() && model.embedding.scale.is_none());
        assert!(
            model
                .decoder
                .stack
                .layers
                .iter()
                .all(|l| l.attn.post.is_none() && l.mlp.post.is_none())
        );
        assert_eq!(model.rotary(5, &device).tables[0].cos.dims(), [1, 5, 1, 2]);
        assert_eq!(config.kv_cache_config(), model.kv_cache_config());
        assert_eq!(model.kv_cache_config().n_layers, 2, "the full layers'");
    }

    /// Olmicro's policy reaches the model: the peri-norms, the projected
    /// gate and the QK-norm, the β scale and the gated norm's epsilon, the
    /// embedding's scale before its norm at its own epsilon, and a rotary
    /// table that rotates nothing.
    #[test]
    #[serial]
    fn test_olmicro_style_policy_reaches_the_model() {
        let device = cpu_device();
        let config = olmicro_style().with_rms_eps(1e-5);
        assert_config_eq(
            "rotary",
            &config.rotary(),
            &RotaryEmbeddingConfig::unrotated(8),
        );
        let model: LmDecoderModel = config.init(&device);
        assert_eq!(config.kv_cache_config(), model.kv_cache_config());
        let stack = &model.decoder.stack;
        assert_eq!(stack.layer_attends(), [false, true, false, true]);
        assert_eq!(stack.norm.epsilon(), Some(1e-5));
        for layer in &stack.layers {
            for norm in [
                &layer.attn.pre,
                &layer.attn.post,
                &layer.mlp.pre,
                &layer.mlp.post,
            ] {
                assert_eq!(
                    norm.as_ref().and_then(|n| n.epsilon()),
                    Some(1e-5),
                    "a peri-norm at rms_eps"
                );
            }
        }
        match &stack.layers[1].attn.branch {
            TokenMixer::Attention(attn) => {
                assert_eq!(
                    attn.output_gate,
                    Some(AttentionOutputGate::ElementwiseProjected)
                );
                assert!(attn.q_norm.is_some() && attn.k_norm.is_some());
            }
            other => panic!("a full layer attends: {other:?}"),
        }
        match &stack.layers[0].attn.branch {
            TokenMixer::GatedDeltaNet(net) => assert_eq!(net.beta_scale, 2.0),
            other => panic!("a linear layer is a DeltaNet: {other:?}"),
        }
        let structure = config.to_structure().to_structure();
        match &structure.decoder.stack.layers[0].attn {
            TokenMixerConfig::GatedDeltaNet(net) => {
                assert_eq!(gated_norm_eps(net), 1e-5, "linear_norm_eps")
            }
            other => panic!("a linear layer is a DeltaNet: {other:?}"),
        }
        let embedding = &model.embedding;
        assert_eq!(embedding.scale, Some(4.0));
        assert_eq!(embedding.scale_order, EmbeddingScaleOrder::BeforeNorm);
        assert_eq!(
            embedding.norm.as_ref().and_then(|n| n.epsilon()),
            Some(1e-3),
            "embed_norm_eps"
        );
        assert_eq!(model.rotary(5, &device).tables[0].cos.dims()[3], 0);
    }

    /// The embedding's scale and norm are apart: a scale alone, a norm
    /// alone.
    #[test]
    fn test_embedding_scale_and_norm_apart() {
        let scaled = config().with_embed_scale(Some(2.0)).embedding();
        assert_eq!(
            (scaled.scale, scaled.scale_order, scaled.norm.is_none()),
            (Some(2.0), EmbeddingScaleOrder::BeforeNorm, true)
        );
        let normed = config().with_embed_norm_eps(Some(1e-4)).embedding();
        assert_eq!(normed.scale, None);
        match normed.norm {
            Some(BunsenNormalizationConfig::Rms(rms)) => assert_eq!(rms.epsilon, 1e-4),
            other => panic!("the embedding's norm is an RMS norm: {other:?}"),
        }
    }

    /// With experts, every layer's feed-forward is the mixture.
    #[test]
    #[serial]
    fn test_experts_in_every_layer() {
        let model: LmDecoderModel = config()
            .with_moe(Some(LmSparseMoeConfig::new(4, 2, 8)))
            .init(&cpu_device());
        for layer in &model.decoder.stack.layers {
            assert!(
                matches!(layer.mlp.branch, TransformerFeedForward::Moe(_)),
                "{:?}",
                layer.mlp.branch
            );
        }
    }

    /// Without layer kinds, every fourth layer is full; the first layers
    /// keep their kinds, stated.
    #[test]
    fn test_every_fourth_layer_is_full_by_default() {
        let default = HybridLmContractConfig::new(40, 16, 8, 4, 2, 8, 24, 2, 4, 4, 3);
        assert_eq!(
            (0..8).map(|i| default.layer_kind(i)).collect::<Vec<_>>(),
            HybridLmContractConfig::every_nth_full(8, 4),
            "every fourth layer full by default"
        );
        assert_eq!(
            default.kinds(),
            HybridLmContractConfig::every_nth_full(8, 4)
        );
        let slice = default.first_layers(5);
        assert_eq!(
            slice.layer_kinds,
            HybridLmContractConfig::every_nth_full(5, 4)
        );
    }

    /// A layer-kind list that does not cover the layers is `Constraint`.
    #[test]
    fn test_layer_kinds_must_cover_the_layers() {
        ErrorMatcher::constraint().assert_err(
            &config()
                .with_layer_kinds(vec![HybridMixerKind::Full])
                .try_stack(),
        );
    }

    /// The attention conventions and the layer interval are the config's:
    /// an ungated output, the other rotary direction, the QK-norm after the
    /// rotary, every third layer full.
    #[test]
    #[serial]
    fn test_convention_fields() {
        let device = cpu_device();
        let model: LmDecoderModel = config()
            .with_attn_output_gate(None)
            .with_rotary_direction(RotaryDirection::Reverse)
            .with_qk_norm_placement(QkNormPlacement::AfterRope)
            .init(&device);
        assert_eq!(
            model.decoder.stack.rotary.direction,
            RotaryDirection::Reverse
        );
        match &model.decoder.stack.layers[1].attn.branch {
            TokenMixer::Attention(attn) => {
                assert_eq!(attn.output_gate, None);
                assert_eq!(attn.qk_norm, QkNormPlacement::AfterRope);
            }
            other => panic!("a full layer attends: {other:?}"),
        }

        let every_third = HybridLmContractConfig::new(40, 16, 6, 4, 2, 8, 24, 2, 4, 4, 3)
            .with_full_attention_interval(3);
        assert_eq!(
            (0..6)
                .map(|i| every_third.layer_kind(i))
                .collect::<Vec<_>>(),
            HybridLmContractConfig::every_nth_full(6, 3)
        );
        assert_eq!(
            every_third.with_every_nth_full().layer_kinds,
            HybridLmContractConfig::every_nth_full(6, 3)
        );
    }
}
