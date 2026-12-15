//! The `OLMo`-family decoder.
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
            },
            decoders::{
                causal::CausalDecoderBlockConfig,
                stack::PatternedStackConfig,
            },
            embedding::{
                EmbeddingScaleOrder,
                RotaryEmbeddingConfig,
                TokenEmbeddingConfig,
            },
            head::LmHeadConfig,
            mixers::GatedDeltaNetConfig,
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
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
};

/// An Olmicro layer's token mixer (`transformers`' `layer_types`:
/// `linear_attention`, `full_attention`).
#[derive(Config, Copy, Debug, PartialEq, Eq)]
pub enum OlmicroLayerKind {
    /// A gated `DeltaNet`: linear attention, with a state in place of a KV
    /// history.
    Linear,

    /// Gated causal self-attention over every earlier position.
    Full,
}

/// Config for [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel):
/// an Olmicro, `transformers`' `OlmicroConfig` (the checkpoints' remote
/// code), as far as a decode needs it.
///
/// A hybrid stack: most layers are linear attention (a gated `DeltaNet`
/// whose write strength may reach 2, [`beta_scale`](Self::beta_scale)), and
/// every few a full attention layer with a per-head QK RMS norm, a sigmoid
/// gate per output channel from a projection of its own, and no positional
/// encoding at all (`NoPE`). Every layer has a `SwiGLU`, and every sublayer an
/// RMS norm before it and another after it, inside the residual (peri-norm).
/// The embedding is scaled by [`embed_scale`](Self::embed_scale), then
/// RMS-normalized with a gain. Every norm applies its gain as stored.
///
/// Implements [`LmDecoderMeta`].
#[derive(Config, Debug)]
pub struct OlmicroContractConfig {
    /// The token count.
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

    /// The feed-forward hidden width.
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
    /// sigmoid ([`GatedDeltaNetConfig::beta_scale`]): 2 with
    /// `linear_allow_neg_eigval`, Olmicro's, else 1.
    #[config(default = 2.0)]
    pub beta_scale: f64,

    /// The linear-attention layers' gated output norm's epsilon: 1e-5, the
    /// default of FLA's fused gated norm, which Olmicro keeps whatever its
    /// `rms_norm_eps`.
    #[config(default = 1e-5)]
    pub linear_norm_eps: f64,

    /// The RMS normalization epsilon: every sublayer's norm, the QK-norms
    /// and the final norm.
    #[config(default = 1e-6)]
    pub rms_eps: f64,

    /// The embedding's scale, applied before its norm, unrounded
    /// ([`EmbeddingScaleOrder::BeforeNorm`]); `None`, `√d_model`, as
    /// `OlmicroConfig` defaults it.
    #[config(default = "None")]
    pub embed_scale: Option<f64>,

    /// The embedding norm's epsilon (`embedding_norm_eps`).
    #[config(default = 1e-6)]
    pub embed_norm_eps: f64,

    /// Each layer's mixer; empty, `OlmicroConfig`'s default
    /// ([`default_layer_kinds`](Self::default_layer_kinds)).
    #[config(default = "Vec::new()")]
    pub layer_kinds: Vec<OlmicroLayerKind>,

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
}

impl LmDecoderMeta for OlmicroContractConfig {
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

impl OlmicroContractConfig {
    /// `OlmicroConfig`'s layers when it is given no `layer_types`: four
    /// linear to one full, every fifth layer full, and the last full when
    /// that leaves none.
    pub fn default_layer_kinds(n: usize) -> Vec<OlmicroLayerKind> {
        let mut kinds: Vec<OlmicroLayerKind> = (0..n)
            .map(|i| {
                if i % 5 == 4 {
                    OlmicroLayerKind::Full
                } else {
                    OlmicroLayerKind::Linear
                }
            })
            .collect();
        if !kinds.contains(&OlmicroLayerKind::Full)
            && let Some(last) = kinds.last_mut()
        {
            *last = OlmicroLayerKind::Full;
        }
        kinds
    }

    /// Each layer's mixer: [`layer_kinds`](Self::layer_kinds), or without
    /// them [`default_layer_kinds`](Self::default_layer_kinds).
    pub fn kinds(&self) -> Vec<OlmicroLayerKind> {
        if self.layer_kinds.is_empty() {
            Self::default_layer_kinds(self.n_layers)
        } else {
            self.layer_kinds.clone()
        }
    }

    /// This config's first `n` layers alone: a slice of the model, which
    /// loads from the whole checkpoint (the later layers' tensors are never
    /// read). What checks a model too large for a device on one: its first
    /// layers' hidden states against `transformers`'.
    ///
    /// # Panics
    /// If `n` is more than the layers.
    pub fn first_layers(
        mut self,
        n: usize,
    ) -> Self {
        assert!(n <= self.n_layers, "{n} of {} layers", self.n_layers);
        let kinds = self.kinds().into_iter().take(n).collect();
        self.n_layers = n;
        self.layer_kinds = kinds;
        self
    }

    /// The embedding's scale: [`embed_scale`](Self::embed_scale), or
    /// `√d_model`.
    pub fn applied_embed_scale(&self) -> f64 {
        self.embed_scale
            .unwrap_or_else(|| (self.d_model as f64).sqrt())
    }

    /// The token embedding: scaled, then RMS-normalized with a gain.
    pub fn embedding(&self) -> TokenEmbeddingConfig {
        TokenEmbeddingConfig::new(self.n_vocab, self.d_model)
            .with_scale(Some(self.applied_embed_scale()))
            .with_scale_order(EmbeddingScaleOrder::BeforeNorm)
            .with_norm(Some(self.rms(0)))
    }

    /// The output head: tied to the embedding or a projection of its own
    /// (`tied_head`), its logits in `logits_dtype`.
    pub fn head(&self) -> LmHeadConfig {
        LmHeadConfig::new(self.d_model, self.n_vocab)
            .with_tied(self.tied_head)
            .with_logits_dtype(self.logits_dtype)
    }

    /// The rotary embedding: none (`NoPE`); it rotates no head dimension.
    pub fn rotary(&self) -> RotaryEmbeddingConfig {
        RotaryEmbeddingConfig::unrotated(self.head_dim)
    }

    /// An RMS norm over `n` features, at [`rms_eps`](Self::rms_eps).
    fn rms(
        &self,
        n: usize,
    ) -> BunsenNormalizationConfig {
        BunsenNormalizationConfig::Rms(RmsNormConfig::new(n).with_epsilon(self.rms_eps))
    }

    /// A layer of `kind`: its mixer, then a `SwiGLU`, each between two RMS
    /// norms (peri-norm).
    fn layer(
        &self,
        kind: OlmicroLayerKind,
    ) -> CausalDecoderBlockConfig {
        let mixer = match kind {
            OlmicroLayerKind::Full => {
                CausalSelfAttentionConfig::new(self.n_heads, self.n_kv_heads, self.d_model)
                    .with_head_dim(Some(self.head_dim))
                    .with_norm(Some(self.rms(self.head_dim)))
                    .with_output_gate(Some(AttentionOutputGate::ElementwiseProjected))
                    .with_softmax_widening(self.softmax_widening)
                    .into()
            }
            OlmicroLayerKind::Linear => GatedDeltaNetConfig::new(
                self.d_model,
                self.linear_key_heads,
                self.linear_value_heads,
                self.linear_key_dim,
                self.linear_value_dim,
            )
            .with_conv_kernel(self.linear_conv_kernel)
            .with_norm(GatedNormConfig::rms(0, self.linear_norm_eps))
            .with_beta_scale(self.beta_scale)
            .into(),
        };
        CausalDecoderBlockConfig::new(
            mixer,
            BunsenGatedMlpConfig::new(self.d_model, self.d_ff).into(),
        )
        .with_norm(self.rms(0))
        .with_post_norms(true)
    }

    /// The decoder stack: two kinds of layer, full and linear, sharing one
    /// rotary table that rotates nothing; an RMS norm over its output.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, for `layer_kinds` of another length than
    /// the layers.
    pub fn try_stack(&self) -> BunsenResult<PatternedStackConfig> {
        if !self.layer_kinds.is_empty() && self.layer_kinds.len() != self.n_layers {
            return Err(ConstraintError::new(
                "OlmicroContractConfig",
                "layer_kinds",
                Rule::Relation {
                    lhs: ("layer_kinds.len".into(), self.layer_kinds.len().to_string()),
                    op: "==",
                    rhs: ("n_layers".into(), self.n_layers.to_string()),
                },
            )
            .into());
        }
        Ok(PatternedStackConfig::new(
            vec![
                self.layer(OlmicroLayerKind::Full),
                self.layer(OlmicroLayerKind::Linear),
            ],
            self.kinds()
                .into_iter()
                .map(|kind| match kind {
                    OlmicroLayerKind::Full => 0,
                    OlmicroLayerKind::Linear => 1,
                })
                .collect(),
            self.rms(0),
            self.rotary(),
        ))
    }
}

/// The language model: [`embedding`](OlmicroContractConfig::embedding),
/// [`head`](OlmicroContractConfig::head) and [`try_stack`](OlmicroContractConfig::try_stack).
///
/// # Errors
/// As [`try_stack`](OlmicroContractConfig::try_stack).
impl ToStructureConfig for OlmicroContractConfig {
    type Structure = LmDecoderVariantConfig;

    fn try_to_structure(&self) -> BunsenResult<LmDecoderVariantConfig> {
        Ok(LmDecoderVariantConfig::new(
            self.embedding(),
            self.head(),
            self.try_stack()?.into(),
        ))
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
            },
            models::language_decoder::LmDecoderModel,
        },
        burner::module::ModuleInit,
        errors::testing::ErrorMatcher,
        support::testing::cpu_device,
    };

    fn config() -> OlmicroContractConfig {
        OlmicroContractConfig::new(40, 16, 4, 4, 2, 8, 24, 2, 4, 4, 6).with_layer_kinds(vec![
            OlmicroLayerKind::Linear,
            OlmicroLayerKind::Full,
            OlmicroLayerKind::Linear,
            OlmicroLayerKind::Full,
        ])
    }

    /// The config's choices reach the model: its meta, each layer's mixer
    /// and its peri-norms, the projected gate and the QK-norm, the
    /// `DeltaNet`'s geometry and β scale, the embedding's scale before its
    /// norm, and a rotary table that rotates nothing.
    #[test]
    #[serial]
    fn test_config_reaches_the_model() {
        let device = cpu_device();
        let model: LmDecoderModel = config().init(&device);
        assert_eq!(model.n_vocab(), 40);
        assert_eq!(model.d_model(), 16);
        assert_eq!(model.n_layers(), 4);
        assert_eq!(model.n_kv_heads(), 2);
        assert_eq!(model.head_dim(), 8);
        let stack = &model.decoder.stack;
        assert_eq!(stack.layer_attends(), [false, true, false, true]);
        assert!(
            stack
                .layers
                .iter()
                .all(|l| l.attn.post.is_some() && l.mlp.post.is_some())
        );
        match &stack.layers[1].attn.branch {
            TokenMixer::Attention(attn) => {
                assert_eq!(
                    attn.output_gate,
                    Some(AttentionOutputGate::ElementwiseProjected)
                );
                assert!(attn.q_norm.is_some() && attn.k_norm.is_some());
                assert_eq!(attn.n_heads(), 4);
            }
            other => panic!("a full layer attends: {other:?}"),
        }
        match &stack.layers[0].attn.branch {
            TokenMixer::GatedDeltaNet(net) => {
                assert_eq!(
                    (
                        net.n_key_heads(),
                        net.n_value_heads(),
                        net.key_dim(),
                        net.value_dim()
                    ),
                    (2, 4, 4, 6)
                );
                assert_eq!(net.beta_scale, 2.0);
            }
            other => panic!("a linear layer is a DeltaNet: {other:?}"),
        }
        let embedding = &model.embedding;
        assert_eq!(embedding.scale, Some(4.0));
        assert_eq!(embedding.scale_order, EmbeddingScaleOrder::BeforeNorm);
        assert!(embedding.norm.is_some());
        assert_eq!(model.rotary(5, &device).tables[0].cos.dims()[3], 0);
    }

    /// Without layer kinds, every fifth layer is full, and the last when
    /// that leaves none, as `OlmicroConfig` defaults them.
    #[test]
    fn test_default_layer_kinds() {
        use OlmicroLayerKind::{
            Full as F,
            Linear as L,
        };
        assert_eq!(
            OlmicroContractConfig::default_layer_kinds(10),
            [L, L, L, L, F, L, L, L, L, F]
        );
        assert_eq!(OlmicroContractConfig::default_layer_kinds(3), [L, L, F]);
        let default = OlmicroContractConfig::new(40, 16, 7, 4, 2, 8, 24, 2, 4, 4, 6);
        assert_eq!(
            default.kinds(),
            OlmicroContractConfig::default_layer_kinds(7)
        );
        let slice = default.first_layers(5);
        assert_eq!(slice.layer_kinds, [L, L, L, L, F]);
    }

    /// A layer-kind list that does not cover the layers is `Constraint`.
    #[test]
    fn test_layer_kinds_must_cover_the_layers() {
        ErrorMatcher::constraint().assert_err(
            &config()
                .with_layer_kinds(vec![OlmicroLayerKind::Full])
                .try_stack(),
        );
    }
}
