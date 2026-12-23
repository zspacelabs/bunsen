//! The Gemma decoder.
use burn::{
    config::Config,
    nn::norm::RmsNormConfig,
    tensor::FloatDType,
};

use crate::{
    blocks::{
        activation::BunsenActivationConfig,
        mlp::BunsenGatedMlpConfig,
        norm::BunsenNormalizationConfig,
        transformers::{
            attention::csa::{
                CausalSelfAttentionConfig,
                QkNormPlacement,
            },
            decoders::{
                causal::CausalDecoderBlockConfig,
                stack::PatternedStackConfig,
            },
            embedding::{
                RopeScaling,
                RotaryDirection,
                RotaryEmbeddingConfig,
                TokenEmbeddingConfig,
            },
            head::LmHeadConfig,
            models::language_decoder::{
                LmContractMeta,
                LmDecoderMeta,
                LmDecoderVariantConfig,
            },
        },
    },
    burner::{
        module::ToStructureConfig,
        tensor::Widening,
    },
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
    ops::transformers::attention::{
        KVCacheConfig,
        KVCacheModel,
    },
};

/// A Gemma layer's attention: over a sliding window, or every earlier
/// position (`transformers`' `layer_types`: `sliding_attention`,
/// `full_attention`).
#[derive(Config, Copy, Debug, PartialEq, Eq)]
pub enum GemmaLayerKind {
    /// Attention over the last `sliding_window` positions, with the local
    /// rotary table where the model has one.
    Sliding,

    /// Attention over every earlier position, with the global rotary table.
    Full,
}

/// Config for [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel): `transformers`' `GemmaConfig`,
/// `Gemma2Config` and `Gemma3TextConfig`, as far as a decode needs them.
/// One config covers the three generations; their choices are its fields:
///
/// - Gemma 1: pre-norms only, one rotary table, no window, no caps;
/// - Gemma 2: [`post_norms`](Self::post_norms) (the sandwich), a sliding window
///   on alternate layers, the attention and final soft-caps, and a
///   `query_pre_attn_scalar`;
/// - Gemma 3: Gemma 2's sandwich and window (five sliding layers to one full
///   one), QK-norm, and a local rotary table for the sliding layers beside the
///   global one, which alone a linear factor scales.
///
/// Every generation: `1 + w` RMS norms (loaded as `1 + w`, the norms applying
/// the gain as stored), a `GeGLU`, the embedding scaled by `√d_model`, the
/// head tied to it, attention's softmax and the logits in f32.
///
/// Implements [`LmDecoderMeta`] and [`LmContractMeta`].
#[derive(Config, Debug)]
pub struct GemmaContractConfig {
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
    #[config(default = 1e-6)]
    pub rms_eps: f64,

    /// The scores are scaled by `query_pre_attn_scalar^-0.5`; `None`, by the
    /// head width's.
    #[config(default = "None")]
    pub query_pre_attn_scalar: Option<f64>,

    /// Whether each sublayer's output is normalized before the residual add
    /// (Gemma 2 and 3).
    #[config(default = false)]
    pub post_norms: bool,

    /// Whether the queries and keys are RMS normalized, over the head width,
    /// before the rotary embedding (Gemma 3).
    #[config(default = false)]
    pub qk_norm: bool,

    /// Each layer's attention kind; empty, every layer full.
    #[config(default = "Vec::new()")]
    pub layer_kinds: Vec<GemmaLayerKind>,

    /// The sliding layers' window.
    #[config(default = "None")]
    pub sliding_window: Option<usize>,

    /// The global rotary table's base: the full layers', and every layer's
    /// without a local one.
    #[config(default = 10000.0)]
    pub rope_theta: f64,

    /// The global rotary table's scaling.
    #[config(default = "RopeScaling::None")]
    pub rope_scaling: RopeScaling,

    /// The local rotary table's base, the sliding layers' (Gemma 3), never
    /// scaled; `None`, they take the global table.
    #[config(default = "None")]
    pub rope_local_theta: Option<f64>,

    /// The soft-cap on the attention scores (Gemma 2's 50).
    #[config(default = "None")]
    pub attn_softcap: Option<f64>,

    /// The soft-cap on the logits (Gemma 2's 30).
    #[config(default = "None")]
    pub final_softcap: Option<f64>,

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

impl LmDecoderMeta for GemmaContractConfig {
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

impl LmContractMeta for GemmaContractConfig {
    /// Always: every generation ties its head to the embedding.
    fn tied_head(&self) -> bool {
        true
    }

    fn logits_dtype(&self) -> Option<FloatDType> {
        self.logits_dtype
    }

    fn kv_cache_pre_size(&self) -> usize {
        self.kv_cache_pre_size
    }

    /// The first `n` layers, and the first `n` of the
    /// [`layer_kinds`](GemmaContractConfig::layer_kinds) where it states them.
    fn truncate_layers(
        mut self,
        n: usize,
    ) -> Self {
        self.n_layers = n;
        self.layer_kinds.truncate(n);
        self
    }

    /// The head: tied to the embedding, its logits soft-capped by
    /// [`final_softcap`](GemmaContractConfig::final_softcap) and in
    /// [`logits_dtype`](GemmaContractConfig::logits_dtype).
    fn lm_head(&self) -> LmHeadConfig {
        LmHeadConfig::new(self.d_model, self.n_vocab)
            .with_softcap(self.final_softcap)
            .with_logits_dtype(self.logits_dtype)
    }
}

/// The cache a Gemma of this config decodes with, before it is built: the
/// built model's, its structure's ([`LmDecoderVariantConfig`]'s): its KV
/// heads, head width and layer count, the sliding layers keeping only their
/// window, [`kv_cache_pre_size`](GemmaContractConfig::kv_cache_pre_size)
/// positions up front, uncapped.
///
/// # Panics
/// If the config does not lower ([`try_stack`](GemmaContractConfig::try_stack)'s
/// errors).
impl KVCacheModel for GemmaContractConfig {
    fn kv_cache_config(&self) -> KVCacheConfig {
        self.to_structure().kv_cache_config()
    }
}

impl GemmaContractConfig {
    /// `n` layers, every `full_every`-th full and the rest sliding:
    /// `transformers`' pattern, from layer `full_every - 1`.
    pub fn every_nth_full(
        n: usize,
        full_every: usize,
    ) -> Vec<GemmaLayerKind> {
        (0..n)
            .map(|i| {
                if (i + 1) % full_every == 0 {
                    GemmaLayerKind::Full
                } else {
                    GemmaLayerKind::Sliding
                }
            })
            .collect()
    }

    /// Layer `i`'s attention kind.
    pub fn layer_kind(
        &self,
        i: usize,
    ) -> GemmaLayerKind {
        self.layer_kinds
            .get(i)
            .copied()
            .unwrap_or(GemmaLayerKind::Full)
    }

    /// The token embedding: scaled by `√d_model`.
    pub fn embedding(&self) -> TokenEmbeddingConfig {
        self.plain_embedding()
            .with_scale(Some((self.d_model as f64).sqrt()))
    }

    /// A layer of `kind`.
    fn layer(
        &self,
        kind: GemmaLayerKind,
    ) -> CausalDecoderBlockConfig {
        let norm =
            |n| BunsenNormalizationConfig::Rms(RmsNormConfig::new(n).with_epsilon(self.rms_eps));
        let window = match kind {
            GemmaLayerKind::Sliding => self.sliding_window,
            GemmaLayerKind::Full => None,
        };
        CausalDecoderBlockConfig::new(
            CausalSelfAttentionConfig::new(self.n_heads, self.n_kv_heads, self.d_model)
                .with_head_dim(Some(self.head_dim))
                .with_norm(self.qk_norm.then(|| norm(self.head_dim)))
                .with_qk_norm(QkNormPlacement::BeforeRope)
                .with_sliding_window(window)
                .with_score_scale(self.query_pre_attn_scalar.map(|s| s.powf(-0.5)))
                .with_attn_softcap(self.attn_softcap)
                .with_softmax_widening(self.softmax_widening)
                .into(),
            BunsenGatedMlpConfig::new(self.d_model, self.d_ff)
                .with_act(BunsenActivationConfig::GeluApproximate)
                .into(),
        )
        .with_norm(norm(0))
        .with_post_norms(self.post_norms)
    }

    /// A rotary table of base `theta`, scaled by `scaling`, in the
    /// `rotate_half` convention.
    fn rotary(
        &self,
        theta: f64,
        scaling: RopeScaling,
    ) -> RotaryEmbeddingConfig {
        RotaryEmbeddingConfig::new(0, self.head_dim)
            .with_base(theta)
            .with_scaling(scaling)
            .with_direction(RotaryDirection::Forward)
    }

    /// The decoder stack: two kinds of layer, sliding and full, each with
    /// its rotary table; RMS norms over the stack's output.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, for `layer_kinds` of another length than
    /// the layers, or a sliding layer without a window.
    pub fn try_stack(&self) -> BunsenResult<PatternedStackConfig> {
        if !self.layer_kinds.is_empty() && self.layer_kinds.len() != self.n_layers {
            return Err(ConstraintError::new(
                "GemmaContractConfig",
                "layer_kinds",
                Rule::Relation {
                    lhs: ("layer_kinds.len".into(), self.layer_kinds.len().to_string()),
                    op: "==",
                    rhs: ("n_layers".into(), self.n_layers.to_string()),
                },
            )
            .into());
        }
        let sliding = self.layer_kinds.contains(&GemmaLayerKind::Sliding);
        if sliding && self.sliding_window.is_none() {
            return Err(
                ConstraintError::zero_or_empty("GemmaContractConfig", "sliding_window").into(),
            );
        }
        let global = self.rotary(self.rope_theta, self.rope_scaling.clone());
        let (alts, sliding_rotary) = match self.rope_local_theta {
            Some(theta) => (vec![self.rotary(theta, RopeScaling::None)], Some(0)),
            None => (Vec::new(), None),
        };
        let norm = BunsenNormalizationConfig::Rms(RmsNormConfig::new(0).with_epsilon(self.rms_eps));
        Ok(PatternedStackConfig::new(
            vec![
                self.layer(GemmaLayerKind::Full),
                self.layer(GemmaLayerKind::Sliding),
            ],
            (0..self.n_layers)
                .map(|i| match self.layer_kind(i) {
                    GemmaLayerKind::Full => 0,
                    GemmaLayerKind::Sliding => 1,
                })
                .collect(),
            norm,
            global,
        )
        .with_rotary_alts(alts)
        .with_kind_rotary(vec![None, sliding_rotary]))
    }
}

/// The language model: [`embedding`](GemmaContractConfig::embedding),
/// the [head](LmContractMeta::lm_head) and
/// [`try_stack`](GemmaContractConfig::try_stack), its KV
/// cache [`kv_cache_pre_size`](GemmaContractConfig::kv_cache_pre_size) positions up
/// front.
///
/// # Errors
/// As [`try_stack`](GemmaContractConfig::try_stack).
impl ToStructureConfig for GemmaContractConfig {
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
        blocks::transformers::models::language_decoder::LmDecoderModel,
        burner::module::ModuleInit,
        support::testing::cpu_device,
    };

    fn config() -> GemmaContractConfig {
        GemmaContractConfig::new(40, 12, 3, 2, 1, 8, 24)
            .with_post_norms(true)
            .with_qk_norm(true)
            .with_layer_kinds(vec![
                GemmaLayerKind::Sliding,
                GemmaLayerKind::Full,
                GemmaLayerKind::Sliding,
            ])
            .with_sliding_window(Some(4))
            .with_rope_theta(1_000_000.0)
            .with_rope_scaling(RopeScaling::Linear { factor: 2.0 })
            .with_rope_local_theta(Some(10_000.0))
            .with_query_pre_attn_scalar(Some(16.0))
    }

    /// The config's choices reach the stack: the kinds' windows and tables,
    /// the score scale, the norms.
    #[test]
    fn test_config_reaches_the_stack() {
        let stack = config().try_stack().unwrap();
        assert_eq!(stack.layer_kinds, [1, 0, 1]);
        assert_eq!(stack.kinds[0].attn.attention().sliding_window, None);
        assert_eq!(stack.kinds[1].attn.attention().sliding_window, Some(4));
        assert_eq!(stack.kinds[0].attn.attention().score_scale, Some(0.25));
        assert!(stack.kinds[0].attn.attention().norm.is_some() && stack.kinds[0].post_norms);
        assert_eq!(stack.rotary.base, 1_000_000.0);
        assert_eq!(stack.rotary.scaling, RopeScaling::Linear { factor: 2.0 });
        assert_eq!(stack.rotary_alts[0].base, 10_000.0);
        assert_eq!(stack.kind_rotary, [None, Some(0)]);
    }

    /// The model answers the config's meta, scales its embedding by
    /// `sqrt(d_model)`, and ties its head.
    #[test]
    #[serial]
    fn test_the_model_meta() {
        let model: LmDecoderModel = config().init(&cpu_device());
        assert_eq!(
            (
                model.n_vocab(),
                model.d_model(),
                model.n_layers(),
                model.n_kv_heads(),
                model.head_dim()
            ),
            (40, 12, 3, 1, 8)
        );
        assert_eq!(model.embedding.scale, Some(12f64.sqrt()));
        assert!(model.decoder.head.proj.is_none(), "tied");
    }

    /// The model's KV cache, the config's too, windows the sliding layers and
    /// grows by one chunk, unless pre-sized; a slice keeps its layers' kinds.
    #[test]
    #[serial]
    fn test_the_kv_cache_config() {
        let device = cpu_device();
        let config = config();
        let model: LmDecoderModel = config.init(&device);
        assert_eq!(
            model.kv_cache_config().layer_windows,
            [Some(4), None, Some(4)]
        );
        assert_eq!(model.kv_cache_config().seq_len, 1024, "one growth chunk");
        assert_eq!(config.kv_cache_config(), model.kv_cache_config());

        let sized: LmDecoderModel = config.clone().with_kv_cache_pre_size(64).init(&device);
        assert_eq!(sized.kv_cache_config().seq_len, 64);

        assert_eq!(
            config.first_layers(2).kv_cache_config().layer_windows,
            [Some(4), None]
        );
    }

    /// A config whose kinds do not cover the layers, or whose sliding layers
    /// have no window, is refused.
    #[test]
    fn test_refusals() {
        use crate::errors::testing::ErrorMatcher;
        ErrorMatcher::constraint()
            .message_contains("layer_kinds")
            .assert_err(
                &config()
                    .with_layer_kinds(vec![GemmaLayerKind::Full])
                    .try_stack(),
            );
        ErrorMatcher::constraint()
            .message_contains("sliding_window")
            .assert_err(&config().with_sliding_window(None).try_stack());
        ErrorMatcher::constraint()
            .message_contains("sliding_window")
            .assert_err(&config().with_sliding_window(None).try_to_structure());
    }
}
