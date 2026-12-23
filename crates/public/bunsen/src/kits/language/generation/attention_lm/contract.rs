//! The softmax-attention decoder's contract.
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
                stack::{
                    DecoderStackVariantConfig,
                    PatternedStackConfig,
                    UniformStackConfig,
                },
            },
            embedding::{
                RopeScaling,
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
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
        WithOkOrPanic,
    },
    ops::transformers::attention::{
        KVCacheConfig,
        KVCacheModel,
    },
};

/// The cache a model of this config decodes with, before it is built: the
/// built model's, its structure's ([`LmDecoderVariantConfig`]'s): its KV
/// heads, head width and layer count,
/// [`kv_cache_pre_size`](AttentionLmContractConfig::kv_cache_pre_size)
/// positions up front, uncapped.
impl KVCacheModel for AttentionLmContractConfig {
    fn kv_cache_config(&self) -> KVCacheConfig {
        self.to_structure().kv_cache_config()
    }
}

/// Config for [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel):
/// a decoder-only language model of softmax-attention layers, as far as a
/// decode needs it.
///
/// Every layer is a pre-norm residual block: grouped-query causal
/// self-attention under a rotary embedding, then a `SwiGLU` or, in the layers
/// [`is_sparse`](Self::is_sparse) picks, the [`moe`](Self::moe)'s sparse
/// mixture of experts. The embedding is a plain table; the head the embedding
/// or a projection of its own ([`tied_head`](Self::tied_head)); every norm an
/// RMS norm.
///
/// Its defaults are `transformers`' `LlamaConfig`'s, with every feature off:
/// an RMS epsilon of 1e-6, a rotary base of 1e4 unscaled, a head of its own,
/// no QK-norm and no experts. `Qwen3Config` turns on a QK-norm before the
/// rotary embedding and ties the head; `Qwen3MoeConfig` adds experts in the
/// layers its `decoder_sparse_step` and `mlp_only_layers` pick; `OlmoeConfig`
/// normalizes each projection's whole width and puts experts in every layer.
///
/// Implements [`LmDecoderMeta`] and [`LmContractMeta`].
#[derive(Config, Debug)]
pub struct AttentionLmContractConfig {
    /// The token count: the embedding's rows, which may exceed the
    /// tokenizer's ids.
    pub n_vocab: usize,

    /// The model width.
    pub d_model: usize,

    /// The layer count.
    pub n_layers: usize,

    /// The query head count.
    pub n_heads: usize,

    /// The key/value head count: [`n_heads`](Self::n_heads) for multi-head
    /// attention, fewer for grouped-query.
    pub n_kv_heads: usize,

    /// The head width.
    pub head_dim: usize,

    /// The dense feed-forward's hidden width: the `SwiGLU` of every layer
    /// that is not sparse; unused when every layer is.
    pub d_ff: usize,

    /// The RMS normalization epsilon: every sublayer's norm, the final norm,
    /// and the QK-norm unless [`qk_norm_eps`](Self::qk_norm_eps) says.
    #[config(default = 1e-6)]
    pub rms_eps: f64,

    /// The rotary embedding's base.
    #[config(default = 10_000.0)]
    pub rope_theta: f64,

    /// The rotary embedding's frequency scaling: none, or one a checkpoint's
    /// config carries (`linear`, `llama3`'s NTK-by-parts, `YaRN`).
    #[config(default = "RopeScaling::None")]
    pub rope_scaling: RopeScaling,

    /// Whether the output head is the embedding (`transformers`'
    /// `tie_word_embeddings`); otherwise it is a linear map of its own.
    #[config(default = false)]
    pub tied_head: bool,

    /// The attention's query/key normalization, an RMS norm, and where it
    /// applies: per head before the rotary embedding
    /// ([`QkNormPlacement::BeforeRope`], `transformers`' Qwen3's), over each
    /// projection's whole width before the split into heads
    /// ([`QkNormPlacement::Projection`], its `OLMoE`'s), or per head after the
    /// rotary embedding; `None`, no QK-norm (its Llama's).
    #[config(default = "None")]
    pub qk_norm: Option<QkNormPlacement>,

    /// The QK-norm's epsilon; `None`, [`rms_eps`](Self::rms_eps) (one
    /// `rms_norm_eps` for every norm).
    #[config(default = "None")]
    pub qk_norm_eps: Option<f64>,

    /// The experts (`transformers`' `Qwen3MoeConfig`'s and `OlmoeConfig`'s
    /// fields beyond a dense model's: a softmax router over them, its top
    /// [`top_k`](LmSparseMoeConfig::top_k) chosen, and their `SwiGLU`s), in
    /// the layers [`is_sparse`](Self::is_sparse) picks; `None`, a dense model.
    #[config(default = "None")]
    pub moe: Option<LmSparseMoeConfig>,

    /// With [`moe`](Self::moe), every `sparse_step`-th layer is sparse
    /// (`decoder_sparse_step`); 1, every layer.
    #[config(default = 1)]
    pub sparse_step: usize,

    /// With [`moe`](Self::moe), the layers that stay dense whatever
    /// [`sparse_step`](Self::sparse_step) says (`mlp_only_layers`).
    #[config(default = "Vec::new()")]
    pub dense_layers: Vec<usize>,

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

    /// The positions the KV cache allocates up front: one growth chunk. The
    /// model builds its rotary tables to order, so it has no positional cap
    /// of its own; a caller that knows a decode's length sizes (and caps) the
    /// cache to it.
    #[config(default = 1024)]
    pub kv_cache_pre_size: usize,
}

impl AttentionLmContractConfig {
    /// The rotary embedding for `seq_len` positions: the base, scaled by
    /// [`rope_scaling`](Self::rope_scaling).
    pub fn rotary(
        &self,
        seq_len: usize,
    ) -> RotaryEmbeddingConfig {
        RotaryEmbeddingConfig::new(seq_len, self.head_dim)
            .with_base(self.rope_theta)
            .with_scaling(self.rope_scaling.clone())
            .with_direction(self.rotary_direction)
    }

    /// Whether layer `i` is sparse: with [`moe`](Self::moe) (of some
    /// experts), when `i + 1` is a multiple of
    /// [`sparse_step`](Self::sparse_step) and
    /// [`dense_layers`](Self::dense_layers) does not hold `i`; the others
    /// keep the dense `SwiGLU`.
    pub fn is_sparse(
        &self,
        i: usize,
    ) -> bool {
        self.moe.as_ref().is_some_and(|moe| moe.n_experts > 0)
            && !self.dense_layers.contains(&i)
            && self.sparse_step > 0
            && (i + 1).is_multiple_of(self.sparse_step)
    }

    /// A decoder layer: RMS norms, multi-head or grouped-query attention with
    /// no biases and the [`qk_norm`](Self::qk_norm), if any, and a `SwiGLU`
    /// of [`d_ff`](Self::d_ff), or, `sparse`, the [`moe`](Self::moe)'s sparse
    /// mixture of experts.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause ([`Rule::Missing`] on `moe`), if `sparse`
    /// without [`moe`](Self::moe).
    pub fn try_layer(
        &self,
        sparse: bool,
    ) -> BunsenResult<CausalDecoderBlockConfig> {
        let ffn: TransformerFeedForwardConfig = match (sparse, &self.moe) {
            (false, _) => BunsenGatedMlpConfig::new(self.d_model, self.d_ff).into(),
            (true, Some(moe)) => moe.feed_forward(self.d_model).into(),
            (true, None) => {
                return Err(ConstraintError::new(
                    "AttentionLmContractConfig",
                    "moe",
                    Rule::Missing,
                )
                .into());
            }
        };
        let attn = CausalSelfAttentionConfig::new(self.n_heads, self.n_kv_heads, self.d_model)
            .with_head_dim(Some(self.head_dim))
            .with_softmax_widening(self.softmax_widening);
        let attn = match self.qk_norm {
            None => attn.with_norm(None),
            Some(placement) => attn
                .with_norm(Some(
                    self.norm(self.head_dim, self.qk_norm_eps.unwrap_or(self.rms_eps)),
                ))
                .with_qk_norm(placement),
        };
        Ok(CausalDecoderBlockConfig::new(attn.into(), ffn).with_norm(self.norm(0, self.rms_eps)))
    }

    /// [`try_layer`](Self::try_layer), panicking on its error.
    ///
    /// # Panics
    /// If `sparse` without [`moe`](Self::moe).
    #[track_caller]
    pub fn layer(
        &self,
        sparse: bool,
    ) -> CausalDecoderBlockConfig {
        self.try_layer(sparse).ok_or_panic()
    }

    /// A dense decoder stack: `n_layers` dense layers alike
    /// ([`layer`](Self::layer)), whether or not the config has a
    /// [`moe`](Self::moe).
    pub fn dense_stack(&self) -> UniformStackConfig {
        self.uniform_stack(false)
    }

    /// The decoder stack, each layer sparse as
    /// [`is_sparse`](Self::is_sparse) says: the
    /// [`dense_stack`](Self::dense_stack) when no layer is sparse, `n_layers`
    /// sparse layers alike when every layer is, and otherwise the sparse
    /// layers among the dense ones.
    pub fn stack(&self) -> DecoderStackVariantConfig {
        let sparse: Vec<bool> = (0..self.n_layers).map(|i| self.is_sparse(i)).collect();
        if !sparse.contains(&true) {
            self.dense_stack().into()
        } else if !sparse.contains(&false) {
            self.uniform_stack(true).into()
        } else {
            PatternedStackConfig::new(
                vec![self.layer(false), self.layer(true)],
                sparse.into_iter().map(usize::from).collect(),
                self.norm(0, self.rms_eps),
                self.rotary(0),
            )
            .into()
        }
    }

    /// `n_layers` layers alike, every one sparse or every one dense.
    ///
    /// # Panics
    /// If `sparse` without [`moe`](Self::moe).
    fn uniform_stack(
        &self,
        sparse: bool,
    ) -> UniformStackConfig {
        UniformStackConfig::new(
            self.n_layers,
            self.layer(sparse),
            self.norm(0, self.rms_eps),
            self.rotary(0),
        )
    }

    /// An RMS norm of width `n` (0: the model's, burn's lazy width).
    fn norm(
        &self,
        n: usize,
        eps: f64,
    ) -> BunsenNormalizationConfig {
        BunsenNormalizationConfig::Rms(RmsNormConfig::new(n).with_epsilon(eps))
    }
}

/// The language model: a [plain embedding](LmContractMeta::plain_embedding),
/// the [head](LmContractMeta::lm_head) and
/// [`stack`](AttentionLmContractConfig::stack), its KV cache
/// [`kv_cache_pre_size`](AttentionLmContractConfig::kv_cache_pre_size)
/// positions up front.
///
/// # Errors
/// Never: the lowering is total.
impl ToStructureConfig for AttentionLmContractConfig {
    type Structure = LmDecoderVariantConfig;

    fn try_to_structure(&self) -> BunsenResult<LmDecoderVariantConfig> {
        Ok(
            LmDecoderVariantConfig::new(self.plain_embedding(), self.lm_head(), self.stack())
                .with_kv_cache_pre_size(self.kv_cache_pre_size),
        )
    }
}

impl LmDecoderMeta for AttentionLmContractConfig {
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

impl LmContractMeta for AttentionLmContractConfig {
    fn tied_head(&self) -> bool {
        self.tied_head
    }

    fn logits_dtype(&self) -> Option<FloatDType> {
        self.logits_dtype
    }

    fn kv_cache_pre_size(&self) -> usize {
        self.kv_cache_pre_size
    }

    /// The first `n` layers; a model with experts keeps its pattern, the
    /// [`is_sparse`](AttentionLmContractConfig::is_sparse) rules over each
    /// layer's index.
    fn truncate_layers(
        mut self,
        n: usize,
    ) -> Self {
        self.n_layers = n;
        self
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
        blocks::{
            norm::BunsenNormalization,
            transformers::{
                attention::csa::CausalSelfAttentionMeta,
                embedding::TokenTableMeta,
                head::LmHeadMeta,
                mixers::{
                    TokenMixer,
                    TokenMixerConfig,
                },
                mlp::TransformerFeedForward,
                models::language_decoder::{
                    LmDecoderModel,
                    LmKvForwardHidden,
                },
                moe::router::TopKRouterMeta,
            },
        },
        burner::module::ModuleInit,
        errors::testing::ErrorMatcher,
        kits::{
            language::generation::driver::CachedLm,
            support::decoding::{
                SearchConfig,
                StackedLm,
                decode_cached,
            },
        },
        ops::transformers::attention::KVCacheStorage,
        support::testing::{
            ROUNDING,
            assert_config_eq,
            assert_meta,
            assert_tensors_close,
            cpu_device,
            expect_variant,
        },
    };

    /// A dense config non-default in every field a dense model reads.
    fn non_default() -> AttentionLmContractConfig {
        AttentionLmContractConfig::new(40, 12, 2, 3, 1, 6, 20)
            .with_rms_eps(1e-5)
            .with_rope_theta(500.0)
            .with_rope_scaling(RopeScaling::NtkByParts {
                factor: 8.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_context: 64,
            })
            .with_tied_head(true)
            .with_qk_norm(Some(QkNormPlacement::AfterRope))
            .with_qk_norm_eps(Some(1e-3))
            .with_softmax_widening(Widening::NONE)
            .with_logits_dtype(None)
            .with_rotary_direction(RotaryDirection::Reverse)
            .with_kv_cache_pre_size(64)
    }

    /// A small model with experts: four query heads to two key/value heads
    /// of 6, over a 16-wide model; eight experts of 10, three per token.
    fn with_experts() -> AttentionLmContractConfig {
        AttentionLmContractConfig::new(40, 16, 3, 4, 2, 6, 24)
            .with_moe(Some(LmSparseMoeConfig::new(8, 3, 10)))
    }

    /// The attention config of a layer.
    fn attention(layer: &CausalDecoderBlockConfig) -> &CausalSelfAttentionConfig {
        expect_variant!(
            let TokenMixerConfig::Attention(attn) = &layer.attn,
            "an attention layer",
        );
        attn
    }

    /// The width of an RMS QK-norm.
    fn norm_width(norm: Option<&BunsenNormalization>) -> usize {
        match norm {
            Some(BunsenNormalization::Rms(n)) => n.gamma.dims()[0],
            other => panic!("an RMS QK-norm: {other:?}"),
        }
    }

    /// The defaults are `LlamaConfig`'s with every feature off: an RMS
    /// epsilon of 1e-6, a rotary base of 1e4 unscaled in `rotate_half`'s
    /// direction, a head of its own, no QK-norm, no experts, and attention
    /// without biases.
    #[test]
    fn test_defaults_are_llamas() {
        let config = AttentionLmContractConfig::new(40, 12, 2, 3, 1, 6, 20);
        assert_eq!(config.rms_eps, 1e-6);
        let rotary = config.rotary(8);
        assert_eq!(
            (rotary.base, rotary.scaling, rotary.direction),
            (10_000.0, RopeScaling::None, RotaryDirection::Forward)
        );
        assert!(!config.tied_head);
        assert!(config.qk_norm.is_none() && config.moe.is_none());
        assert_eq!(
            (config.softmax_widening, config.logits_dtype),
            (Widening::F32, Some(FloatDType::F32))
        );
        let layer = config.layer(false);
        let attn = attention(&layer);
        assert!(attn.norm.is_none(), "no QK-norm");
        assert!(!attn.qkv_bias && !attn.output_bias, "no biases");
        assert!(matches!(
            config.stack(),
            DecoderStackVariantConfig::Uniform(_)
        ));
    }

    /// A non-default config's cache pre-size, norm epsilons, rotary, head
    /// and softmax widening reach its structure and its stack.
    #[test]
    fn test_config_reaches_the_stack() {
        let config = non_default();
        let lm = config.to_structure();
        assert_eq!(lm.kv_cache_pre_size, 64);
        assert_eq!(config.kv_cache_config().seq_len, 64);
        assert!(lm.head.tied);
        assert_eq!(lm.head.logits_dtype, None);
        let rotary = config.rotary(8);
        assert_eq!(
            (rotary.base, rotary.scaling, rotary.direction),
            (500.0, config.rope_scaling.clone(), RotaryDirection::Reverse)
        );
        let layer = config.layer(false);
        let attn = attention(&layer);
        expect_variant!(
            let Some(BunsenNormalizationConfig::Rms(qk)) = &attn.norm,
            "an RMS QK-norm",
        );
        assert_eq!(qk.epsilon, 1e-3);
        assert_eq!(attn.qk_norm, QkNormPlacement::AfterRope);
        assert_eq!(attn.softmax_widening, Widening::NONE);
        expect_variant!(
            let BunsenNormalizationConfig::Rms(layer_norm) = &layer.norm,
            "an RMS layer norm",
        );
        assert_eq!(layer_norm.epsilon, 1e-5);
    }

    /// Without its own epsilon, the QK-norm's is
    /// [`rms_eps`](AttentionLmContractConfig::rms_eps).
    #[test]
    fn test_qk_norm_eps_defaults_to_rms_eps() {
        let config = non_default().with_qk_norm_eps(None);
        let layer = config.layer(false);
        expect_variant!(
            let Some(BunsenNormalizationConfig::Rms(qk)) = &attention(&layer).norm,
            "an RMS QK-norm",
        );
        assert_eq!(qk.epsilon, 1e-5);
    }

    /// A sparse layer of a dense config is refused, `Constraint` on its
    /// missing `moe`; a config with experts builds one.
    #[test]
    fn test_a_sparse_layer_needs_experts() {
        ErrorMatcher::constraint()
            .message_contains("moe")
            .assert_err(&non_default().try_layer(true));
        let moe = non_default().with_moe(Some(LmSparseMoeConfig::new(4, 2, 8)));
        assert!(matches!(
            moe.try_layer(true).unwrap().mlp,
            TransformerFeedForwardConfig::Moe(_)
        ));
    }

    /// The stack is uniform when no layer or every layer is sparse, and
    /// patterned otherwise; each lowers to the layers
    /// [`is_sparse`](AttentionLmContractConfig::is_sparse) says.
    #[test]
    fn test_the_stack_follows_the_sparse_layers() {
        let cases = [
            (with_experts().with_moe(None), "uniform", [false; 3]),
            (with_experts(), "uniform", [true; 3]),
            (
                with_experts().with_moe(Some(LmSparseMoeConfig::new(0, 0, 10))),
                "uniform",
                [false; 3],
            ),
            (
                with_experts().with_sparse_step(2),
                "patterned",
                [false, true, false],
            ),
            (
                with_experts().with_dense_layers(vec![0]),
                "patterned",
                [false, true, true],
            ),
        ];
        for (config, shape, sparse) in cases {
            let stack = config.stack();
            let got = match &stack {
                DecoderStackVariantConfig::Uniform(_) => "uniform",
                DecoderStackVariantConfig::Patterned(_) => "patterned",
                DecoderStackVariantConfig::Structure(_) => "structure",
            };
            assert_eq!(got, shape, "{sparse:?}");
            let layers = stack.to_structure().layers;
            assert_eq!(layers.len(), 3);
            for (i, (layer, sparse)) in layers.iter().zip(sparse).enumerate() {
                assert_eq!(config.is_sparse(i), sparse, "layer {i}");
                assert_config_eq(&format!("layer {i}"), layer, &config.layer(sparse));
            }
        }
    }

    /// A non-default config and the model built from it answer the meta
    /// alike, and the model has the config's rotary, QK-norm placement,
    /// widths and tied head.
    #[test]
    #[serial]
    fn test_the_model_answers_the_configs_meta() {
        let config = non_default();
        let model: LmDecoderModel = config.init(&cpu_device());
        assert_meta!([config, model] agree => n_vocab, d_model, n_layers, n_kv_heads, head_dim);
        assert_eq!(config.kv_cache_config(), model.kv_cache_config());
        assert_eq!(model.decoder.stack.rotary.base, config.rope_theta);
        assert_eq!(
            model.decoder.stack.rotary.direction,
            RotaryDirection::Reverse
        );
        let attn = model.decoder.stack.layers[0].attn.branch.attention();
        assert_eq!(attn.qk_norm, QkNormPlacement::AfterRope);
        assert_eq!(norm_width(attn.q_norm.as_ref()), 6);
        assert_eq!(attn.c_q.weight.dims(), [12, 18]);
        assert!(model.decoder.head.is_tied());
    }

    /// A Llama's model: no layer's attention has a QK-norm, and the head is
    /// its own.
    #[test]
    #[serial]
    fn test_a_model_without_qk_norm() {
        let config = AttentionLmContractConfig::new(40, 12, 2, 3, 1, 6, 20);
        let model: LmDecoderModel = config.init(&cpu_device());
        for layer in &model.decoder.stack.layers {
            let attn = layer.attn.branch.attention();
            assert!(attn.q_norm.is_none() && attn.k_norm.is_none(), "no QK-norm");
        }
        assert!(!model.decoder.head.is_tied(), "its own head by default");
    }

    /// An `OLMoE`'s model: every layer's attention normalizes each
    /// projection's whole width, and every layer is sparse, its router the
    /// config's.
    #[test]
    #[serial]
    fn test_a_model_with_projection_qk_norm_and_experts() {
        let config = with_experts().with_qk_norm(Some(QkNormPlacement::Projection));
        let model: LmDecoderModel = config.init(&cpu_device());
        assert_meta!([config, model] agree => n_vocab, d_model, n_layers, n_kv_heads, head_dim);
        assert_eq!(model.decoder.stack.layers.len(), 3);
        for layer in &model.decoder.stack.layers {
            match &layer.attn.branch {
                TokenMixer::Attention(attn) => {
                    assert_eq!((attn.n_heads(), attn.n_kv_heads()), (4, 2));
                    assert_eq!(attn.qk_norm, QkNormPlacement::Projection);
                    assert_eq!(norm_width(attn.q_norm.as_ref()), 4 * 6);
                    assert_eq!(norm_width(attn.k_norm.as_ref()), 2 * 6);
                }
                other => panic!("every layer attends: {other:?}"),
            }
            match &layer.mlp.branch {
                TransformerFeedForward::Moe(moe) => {
                    assert_eq!((moe.router.n_experts(), moe.router.top_k()), (8, 3));
                }
                other => panic!("every layer is sparse: {other:?}"),
            }
        }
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

    /// An untied head is a linear map of its own, which the logits are:
    /// not the embedding's.
    #[test]
    #[serial]
    fn test_untied_head() {
        let device = cpu_device();
        let model: LmDecoderModel =
            AttentionLmContractConfig::new(40, 12, 1, 3, 1, 6, 20).init(&device);
        let head = model.decoder.head.proj.as_ref().expect("an untied head");
        assert_eq!((head.weight.n_rows(), head.weight.d_model()), (40, 12));
        assert!(head.bias.is_none());

        let tokens = Tensor::<2, Int>::from_data([[1, 5, 7]], &device);
        let hidden = model.forward_hidden(model.embed(tokens), &model.rotary(3, &device), None);
        let logits = model.logits(hidden.clone());
        assert_tensors_close(&logits, &head.forward(hidden.clone()), ROUNDING);
        let tied = model.embedding.weight.unembed(hidden);
        assert!(
            !logits.all_close(tied, None, None),
            "the logits are not the embedding's"
        );
    }

    /// A greedy decode through the loop is the argmax of an uncached
    /// forward over the prompt and every token before it; a beam of three
    /// over three copies of the prompt finishes each of its candidates
    /// within the budget.
    #[test]
    #[serial]
    fn test_decode_cached() {
        let device = cpu_device();
        let model: LmDecoderModel = AttentionLmContractConfig::new(40, 12, 2, 3, 1, 6, 20)
            .with_qk_norm(Some(QkNormPlacement::BeforeRope))
            .init(&device);
        let prompt = vec![1i64, 5, 7];
        let ids = |ids: &[i64], rows: usize| {
            let data: Vec<i64> = (0..rows).flat_map(|_| ids.iter().copied()).collect();
            Tensor::<2, Int>::from_data(
                burn::prelude::TensorData::new(data, [rows, ids.len()]),
                &device,
            )
        };

        let budget = 5;
        let mut state = model.decode_state(1, prompt.len() + budget, KVCacheStorage::Auto, &device);
        let first = model.prefill(model.embed(ids(&prompt, 1)), &mut state);
        let mut search = SearchConfig::new().init_search(&[39], 0);
        let out = decode_cached(
            &model,
            &mut state,
            vec![prompt.clone()],
            first,
            budget,
            search.as_mut(),
            &[],
        );
        let generated = out[0][0].tokens_with_stop();
        assert!(!generated.is_empty() && generated.len() <= budget);

        let mut seen = prompt.clone();
        for &token in &generated {
            let r_emb = model.rotary(seen.len(), &device);
            let hidden = model.forward_hidden(model.embed(ids(&seen, 1)), &r_emb, None);
            let n = hidden.dims()[1];
            let expected = model
                .logits(hidden.slice_dim(1, n - 1..n))
                .argmax(2)
                .into_scalar::<i64>();
            assert_eq!(token, expected, "after {seen:?}");
            seen.push(token);
        }

        let mut state = model.decode_state(3, prompt.len() + budget, KVCacheStorage::Auto, &device);
        let first = model.prefill(model.embed(ids(&prompt, 3)), &mut state);
        let mut beam = SearchConfig::new().with_beam_size(3).init_search(&[39], 0);
        let out = decode_cached(
            &model,
            &mut state,
            vec![prompt.clone(); 3],
            first,
            budget,
            beam.as_mut(),
            &[],
        );
        assert_eq!(out.len(), 1, "one group");
        assert_eq!(out[0].len(), 3);
        assert!(out[0].iter().all(|c| c.tokens.len() <= budget));
    }
}
