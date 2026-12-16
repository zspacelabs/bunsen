//! The Qwen3.5 decoder.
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
                RotaryDirection,
                RotaryEmbeddingConfig,
            },
            mixers::GatedDeltaNetConfig,
            mlp::TransformerFeedForwardConfig,
            models::language_decoder::{
                LmContractMeta,
                LmDecoderMeta,
                LmDecoderVariantConfig,
            },
            moe::{
                experts::ExpertStackConfig,
                router::TopKRouterConfig,
                sparse::{
                    SharedExpertConfig,
                    SparseMoeConfig,
                },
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

/// A Qwen3.5 layer's token mixer (`transformers`' `layer_types`:
/// `linear_attention`, `full_attention`).
#[derive(Config, Copy, Debug, PartialEq, Eq)]
pub enum Qwen3_5LayerKind {
    /// A gated `DeltaNet`: linear attention, with a state in place of a KV
    /// history.
    Linear,

    /// Gated causal self-attention over every earlier position.
    Full,
}

/// A Qwen3.5-MoE's experts: `transformers`' `Qwen3_5MoeTextConfig`'s fields
/// beyond a dense Qwen3.5's. Every layer's feed-forward is a mixture of
/// experts, the chosen experts' weights renormalized, beside a shared
/// expert gated by a sigmoid.
#[derive(Config, Debug)]
pub struct Qwen3_5SparseMoeConfig {
    /// The routed experts (`num_experts`).
    pub n_experts: usize,

    /// The experts each token is routed to (`num_experts_per_tok`).
    pub top_k: usize,

    /// Each routed expert's hidden width (`moe_intermediate_size`).
    pub d_expert: usize,

    /// The shared expert's hidden width (`shared_expert_intermediate_size`).
    pub d_shared: usize,
}

impl Qwen3_5SparseMoeConfig {
    /// The feed-forward at width `d_model`.
    pub fn feed_forward(
        &self,
        d_model: usize,
    ) -> SparseMoeConfig {
        SparseMoeConfig::new(
            TopKRouterConfig::new(d_model, self.n_experts, self.top_k).with_norm_top_k(true),
            ExpertStackConfig::new(self.n_experts, d_model, self.d_expert),
        )
        .with_shared(Some(
            SharedExpertConfig::new(self.d_shared).with_gated(true),
        ))
    }
}

/// Config for [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel): `transformers`' `Qwen3_5TextConfig`, as far
/// as a decode needs it.
///
/// A hybrid stack: most layers are linear attention (a gated `DeltaNet`), and
/// every few a full attention layer, with QK-norm, a sigmoid gate on its
/// output, and a rotary embedding over a quarter of each head. Every layer
/// has a `SwiGLU`; every norm but the `DeltaNet`'s gated one is a `1 + w` RMS
/// norm (loaded as `1 + w`, the norms applying the gain as stored;
/// [`zero_centered_norms`](Self::zero_centered_norms)).
///
/// Implements [`LmDecoderMeta`] and [`LmContractMeta`].
#[derive(Config, Debug)]
pub struct Qwen3_5ContractConfig {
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

    /// The RMS normalization epsilon, every norm's.
    #[config(default = 1e-6)]
    pub rms_eps: f64,

    /// The rotary embedding's base.
    #[config(default = 10_000_000.0)]
    pub rope_theta: f64,

    /// The share of each head the rotary embedding rotates, from its first
    /// dimension: `rotary_dim = head_dim · partial_rotary_factor`.
    #[config(default = 0.25)]
    pub partial_rotary_factor: f64,

    /// The full-attention layers' output gate (`attn_output_gate`):
    /// Qwen3.5's elementwise sigmoid gate; `None`, ungated.
    #[config(default = "Some(AttentionOutputGate::Elementwise)")]
    pub attn_output_gate: Option<AttentionOutputGate>,

    /// Each layer's mixer; empty, `transformers`' default, every
    /// [`full_attention_interval`](Self::full_attention_interval)-th layer
    /// full ([`every_nth_full`](Self::every_nth_full)).
    #[config(default = "Vec::new()")]
    pub layer_kinds: Vec<Qwen3_5LayerKind>,

    /// Every how many layers one is full when
    /// [`layer_kinds`](Self::layer_kinds) is empty (`transformers`'
    /// `full_attention_interval`).
    #[config(default = 4)]
    pub full_attention_interval: usize,

    /// Whether the `1 + w` norms (each sublayer's, the QK-norms and the
    /// final norm) store their gain as `w`, as Qwen3.5's do; the loader then
    /// loads `1 + w`. The `DeltaNet`'s gated norm stores its gain as it is
    /// applied either way.
    #[config(default = true)]
    pub zero_centered_norms: bool,

    /// The rotary convention: `transformers`' `rotate_half`.
    #[config(default = "RotaryDirection::Forward")]
    pub rotary_direction: RotaryDirection,

    /// Where the full-attention layers' QK-norm applies: before the rotary
    /// embedding, as `transformers`' Qwen3.5 applies it.
    #[config(default = "QkNormPlacement::BeforeRope")]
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

    /// A Qwen3.5-MoE's experts, every layer's feed-forward; `None`, a dense
    /// Qwen3.5 (its `SwiGLU` [`d_ff`](Self::d_ff) wide).
    #[config(default = "None")]
    pub moe: Option<Qwen3_5SparseMoeConfig>,

    /// The positions the KV cache allocates up front: one growth chunk. A
    /// caller that knows a decode's length sizes (and caps) the cache to it.
    #[config(default = 1024)]
    pub kv_cache_pre_size: usize,
}

impl LmDecoderMeta for Qwen3_5ContractConfig {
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

impl LmContractMeta for Qwen3_5ContractConfig {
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
        let kinds: Vec<Qwen3_5LayerKind> = (0..n).map(|i| self.layer_kind(i)).collect();
        self.n_layers = n;
        self.layer_kinds = kinds;
        self
    }
}

/// The cache a Qwen3.5 of this config decodes with, before it is built: the
/// built model's, its structure's ([`LmDecoderVariantConfig`]'s): its
/// full-attention layers', [`kv_cache_pre_size`](Qwen3_5ContractConfig::kv_cache_pre_size)
/// positions up front, uncapped.
///
/// # Panics
/// If the config does not lower ([`try_stack`](Qwen3_5ContractConfig::try_stack)'s
/// errors).
impl KVCacheModel for Qwen3_5ContractConfig {
    fn kv_cache_config(&self) -> KVCacheConfig {
        self.to_structure().kv_cache_config()
    }
}

impl Qwen3_5ContractConfig {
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
    ) -> Vec<Qwen3_5LayerKind> {
        (0..n)
            .map(|i| {
                if (i + 1).is_multiple_of(interval) {
                    Qwen3_5LayerKind::Full
                } else {
                    Qwen3_5LayerKind::Linear
                }
            })
            .collect()
    }

    /// Layer `i`'s mixer.
    pub fn layer_kind(
        &self,
        i: usize,
    ) -> Qwen3_5LayerKind {
        match self.layer_kinds.get(i) {
            Some(kind) => *kind,
            None if (i + 1).is_multiple_of(self.full_attention_interval) => Qwen3_5LayerKind::Full,
            None => Qwen3_5LayerKind::Linear,
        }
    }

    /// The head dimensions the rotary embedding rotates:
    /// `head_dim · partial_rotary_factor`, rounded down as `transformers`
    /// rounds it.
    pub fn rotary_dim(&self) -> usize {
        (self.head_dim as f64 * self.partial_rotary_factor) as usize
    }

    /// The rotary embedding: over the first [`rotary_dim`](Self::rotary_dim)
    /// dimensions of each head, in [`rotary_direction`](Self::rotary_direction).
    pub fn rotary(&self) -> RotaryEmbeddingConfig {
        RotaryEmbeddingConfig::new(0, self.head_dim)
            .with_base(self.rope_theta)
            .with_rotary_dim(Some(self.rotary_dim()))
            .with_direction(self.rotary_direction)
    }

    /// A layer of `kind`: its mixer, then a `SwiGLU` (or the
    /// [`moe`](Self::moe)'s mixture of experts), each under an RMS norm.
    fn layer(
        &self,
        kind: Qwen3_5LayerKind,
    ) -> CausalDecoderBlockConfig {
        let norm =
            |n| BunsenNormalizationConfig::Rms(RmsNormConfig::new(n).with_epsilon(self.rms_eps));
        let mixer = match kind {
            Qwen3_5LayerKind::Full => {
                CausalSelfAttentionConfig::new(self.n_heads, self.n_kv_heads, self.d_model)
                    .with_head_dim(Some(self.head_dim))
                    .with_norm(Some(norm(self.head_dim)))
                    .with_qk_norm(self.qk_norm_placement)
                    .with_output_gate(self.attn_output_gate)
                    .with_softmax_widening(self.softmax_widening)
                    .into()
            }
            Qwen3_5LayerKind::Linear => GatedDeltaNetConfig::new(
                self.d_model,
                self.linear_key_heads,
                self.linear_value_heads,
                self.linear_key_dim,
                self.linear_value_dim,
            )
            .with_conv_kernel(self.linear_conv_kernel)
            .with_norm(GatedNormConfig::rms(0, self.rms_eps))
            .into(),
        };
        let ffn: TransformerFeedForwardConfig = match &self.moe {
            Some(moe) => moe.feed_forward(self.d_model).into(),
            None => BunsenGatedMlpConfig::new(self.d_model, self.d_ff).into(),
        };
        CausalDecoderBlockConfig::new(mixer, ffn).with_norm(norm(0))
    }

    /// The decoder stack: two kinds of layer, full and linear, sharing one
    /// rotary table (the linear layers take none); RMS norms over its output.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, for `layer_kinds` of another length than
    /// the layers.
    pub fn try_stack(&self) -> BunsenResult<PatternedStackConfig> {
        if !self.layer_kinds.is_empty() && self.layer_kinds.len() != self.n_layers {
            return Err(ConstraintError::new(
                "Qwen3_5ContractConfig",
                "layer_kinds",
                Rule::Relation {
                    lhs: ("layer_kinds.len".into(), self.layer_kinds.len().to_string()),
                    op: "==",
                    rhs: ("n_layers".into(), self.n_layers.to_string()),
                },
            )
            .into());
        }
        let norm = BunsenNormalizationConfig::Rms(RmsNormConfig::new(0).with_epsilon(self.rms_eps));
        Ok(PatternedStackConfig::new(
            vec![
                self.layer(Qwen3_5LayerKind::Full),
                self.layer(Qwen3_5LayerKind::Linear),
            ],
            (0..self.n_layers)
                .map(|i| match self.layer_kind(i) {
                    Qwen3_5LayerKind::Full => 0,
                    Qwen3_5LayerKind::Linear => 1,
                })
                .collect(),
            norm,
            self.rotary(),
        ))
    }
}

/// The language model: a [plain embedding](LmContractMeta::plain_embedding),
/// the [head](LmContractMeta::lm_head) and
/// [`try_stack`](Qwen3_5ContractConfig::try_stack), its KV cache
/// [`kv_cache_pre_size`](Qwen3_5ContractConfig::kv_cache_pre_size) positions
/// up front.
///
/// # Errors
/// As [`try_stack`](Qwen3_5ContractConfig::try_stack).
impl ToStructureConfig for Qwen3_5ContractConfig {
    type Structure = LmDecoderVariantConfig;

    fn try_to_structure(&self) -> BunsenResult<LmDecoderVariantConfig> {
        Ok(LmDecoderVariantConfig::new(
            self.plain_embedding(),
            self.lm_head(),
            self.try_stack()?.into(),
        )
        .with_kv_cache_pre_size(self.kv_cache_pre_size))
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

    fn config() -> Qwen3_5ContractConfig {
        Qwen3_5ContractConfig::new(40, 16, 4, 4, 2, 8, 24, 2, 4, 4, 3)
            .with_partial_rotary_factor(0.5)
            .with_layer_kinds(vec![
                Qwen3_5LayerKind::Linear,
                Qwen3_5LayerKind::Full,
                Qwen3_5LayerKind::Linear,
                Qwen3_5LayerKind::Full,
            ])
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
        assert_eq!(model.rotary(5, &device).tables[0].cos.dims(), [1, 5, 1, 2]);
        assert_eq!(config.kv_cache_config(), model.kv_cache_config());
        assert_eq!(model.kv_cache_config().n_layers, 2, "the full layers'");
    }

    /// Without layer kinds, every fourth layer is full.
    #[test]
    fn test_every_fourth_layer_is_full_by_default() {
        let default = Qwen3_5ContractConfig::new(40, 16, 8, 4, 2, 8, 24, 2, 4, 4, 3);
        assert_eq!(
            (0..8).map(|i| default.layer_kind(i)).collect::<Vec<_>>(),
            Qwen3_5ContractConfig::every_nth_full(8, 4),
            "every fourth layer full by default"
        );
    }

    /// A layer-kind list that does not cover the layers is `Constraint`.
    #[test]
    fn test_layer_kinds_must_cover_the_layers() {
        ErrorMatcher::constraint().assert_err(
            &config()
                .with_layer_kinds(vec![Qwen3_5LayerKind::Full])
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

        let every_third = Qwen3_5ContractConfig::new(40, 16, 6, 4, 2, 8, 24, 2, 4, 4, 3)
            .with_full_attention_interval(3);
        assert_eq!(
            (0..6)
                .map(|i| every_third.layer_kind(i))
                .collect::<Vec<_>>(),
            Qwen3_5ContractConfig::every_nth_full(6, 3)
        );
        assert_eq!(
            every_third.with_every_nth_full().layer_kinds,
            Qwen3_5ContractConfig::every_nth_full(6, 3)
        );
    }
}
