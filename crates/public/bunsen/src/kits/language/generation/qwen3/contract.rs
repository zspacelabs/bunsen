//! The Qwen3 decoder.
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
            },
            moe::{
                experts::ExpertStackConfig,
                router::TopKRouterConfig,
                sparse::SparseMoeConfig,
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

/// The cache a Qwen3 of this config decodes with, before it is built: the
/// built model's, its structure's ([`LmDecoderVariantConfig`]'s): its KV
/// heads, head width and layer count,
/// [`kv_cache_pre_size`](Qwen3ContractConfig::kv_cache_pre_size) positions up
/// front, uncapped.
impl KVCacheModel for Qwen3ContractConfig {
    fn kv_cache_config(&self) -> KVCacheConfig {
        self.to_structure().kv_cache_config()
    }
}

/// A Qwen3-MoE's experts: `transformers`' `Qwen3MoeConfig`'s fields beyond
/// a dense Qwen3's. Layer `i` is sparse unless [`dense_layers`](Self::dense_layers)
/// holds it, when `i + 1` is a multiple of [`sparse_step`](Self::sparse_step);
/// the others keep the dense `SwiGLU`.
#[derive(Config, Debug)]
pub struct Qwen3SparseMoeConfig {
    /// The routed experts (`num_experts`).
    pub n_experts: usize,

    /// The experts each token is routed to (`num_experts_per_tok`).
    pub top_k: usize,

    /// Each expert's hidden width (`moe_intermediate_size`).
    pub d_expert: usize,

    /// Whether the chosen experts' weights are renormalized to sum to one
    /// (`norm_topk_prob`; `transformers`' default is off, every published
    /// Qwen3-MoE turns it on).
    #[config(default = false)]
    pub norm_top_k: bool,

    /// Every `sparse_step`-th layer is sparse (`decoder_sparse_step`).
    #[config(default = 1)]
    pub sparse_step: usize,

    /// Layers that stay dense (`mlp_only_layers`).
    #[config(default = "Vec::new()")]
    pub dense_layers: Vec<usize>,
}

impl Qwen3SparseMoeConfig {
    /// Whether layer `i` is sparse.
    pub fn is_sparse(
        &self,
        i: usize,
    ) -> bool {
        !self.dense_layers.contains(&i)
            && self.n_experts > 0
            && self.sparse_step > 0
            && (i + 1).is_multiple_of(self.sparse_step)
    }

    /// The sparse layers' feed-forward at width `d_model`.
    pub fn feed_forward(
        &self,
        d_model: usize,
    ) -> SparseMoeConfig {
        SparseMoeConfig::new(
            TopKRouterConfig::new(d_model, self.n_experts, self.top_k)
                .with_norm_top_k(self.norm_top_k),
            ExpertStackConfig::new(self.n_experts, d_model, self.d_expert),
        )
    }
}

/// Config for [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel): `transformers`' `Qwen3Config`, as far
/// as a decode needs it, and its `Qwen3MoeConfig` with [`moe`](Self::moe).
///
/// Implements [`LmDecoderMeta`] and [`LmContractMeta`].
#[derive(Config, Debug)]
pub struct Qwen3ContractConfig {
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

    /// The feed-forward hidden width (a Qwen3-MoE's dense layers').
    pub d_ff: usize,

    /// The RMS normalization epsilon.
    #[config(default = 1e-6)]
    pub rms_eps: f64,

    /// The rotary embedding's base.
    #[config(default = 1_000_000.0)]
    pub rope_theta: f64,

    /// The rotary embedding's frequency scaling: none, as every Qwen3
    /// checkpoint ships; `YaRN` at a factor of 4 over a context of 32768
    /// ([`RopeScaling::yarn`]) is the model cards' recipe for 131072 positions.
    #[config(default = "RopeScaling::None")]
    pub rope_scaling: RopeScaling,

    /// Whether the output head is the embedding (`transformers`'
    /// `tie_word_embeddings`); otherwise it is a linear map of its own.
    #[config(default = true)]
    pub tied_head: bool,

    /// A Qwen3-MoE's experts; `None`, a dense Qwen3.
    #[config(default = "None")]
    pub moe: Option<Qwen3SparseMoeConfig>,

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

    /// Where the attention's QK-norm applies: before the rotary embedding,
    /// as `transformers`' Qwen3 applies it.
    #[config(default = "QkNormPlacement::BeforeRope")]
    pub qk_norm_placement: QkNormPlacement,

    /// The QK-norm's epsilon; `None`, [`rms_eps`](Self::rms_eps), as
    /// `transformers`' Qwen3 (one `rms_norm_eps` for every norm).
    #[config(default = "None")]
    pub qk_norm_eps: Option<f64>,

    /// The positions the KV cache allocates up front: one growth chunk.
    /// Qwen3 builds its rotary tables to order, so it has no positional cap of
    /// its own; a caller that knows a decode's length sizes (and caps) the
    /// cache to it.
    #[config(default = 1024)]
    pub kv_cache_pre_size: usize,
}

impl Qwen3ContractConfig {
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

    /// A decoder layer: RMS norms, grouped-query attention with QK-norm
    /// ([`qk_norm_placement`](Self::qk_norm_placement), the release's before
    /// the rotary embedding), and a `SwiGLU`, or, `sparse`, the
    /// [`moe`](Self::moe)'s sparse mixture of experts.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause ([`Rule::Missing`] on `moe`), if `sparse`
    /// without [`moe`](Self::moe).
    pub fn try_layer(
        &self,
        sparse: bool,
    ) -> BunsenResult<CausalDecoderBlockConfig> {
        let qk_eps = self.qk_norm_eps.unwrap_or(self.rms_eps);
        let ffn: TransformerFeedForwardConfig = match (sparse, &self.moe) {
            (false, _) => BunsenGatedMlpConfig::new(self.d_model, self.d_ff).into(),
            (true, Some(moe)) => moe.feed_forward(self.d_model).into(),
            (true, None) => {
                return Err(
                    ConstraintError::new("Qwen3ContractConfig", "moe", Rule::Missing).into(),
                );
            }
        };
        Ok(CausalDecoderBlockConfig::new(
            CausalSelfAttentionConfig::new(self.n_heads, self.n_kv_heads, self.d_model)
                .with_head_dim(Some(self.head_dim))
                .with_norm(Some(self.norm(self.head_dim, qk_eps)))
                .with_qk_norm(self.qk_norm_placement)
                .with_softmax_widening(self.softmax_widening)
                .into(),
            ffn,
        )
        .with_norm(self.norm(0, self.rms_eps)))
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

    /// A dense Qwen3's decoder stack: `n_layers` dense layers alike
    /// ([`layer`](Self::layer)), whether or not the config has a
    /// [`moe`](Self::moe).
    pub fn dense_stack(&self) -> UniformStackConfig {
        UniformStackConfig::new(
            self.n_layers,
            self.layer(false),
            self.norm(0, self.rms_eps),
            self.rotary(0),
        )
    }

    /// The decoder stack: [`dense_stack`](Self::dense_stack), or, a
    /// Qwen3-MoE, its sparse layers among the dense ones.
    pub fn stack(&self) -> DecoderStackVariantConfig {
        match &self.moe {
            None => self.dense_stack().into(),
            Some(moe) => PatternedStackConfig::new(
                vec![self.layer(false), self.layer(true)],
                (0..self.n_layers)
                    .map(|i| usize::from(moe.is_sparse(i)))
                    .collect(),
                self.norm(0, self.rms_eps),
                self.rotary(0),
            )
            .into(),
        }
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
/// [`stack`](Qwen3ContractConfig::stack), its KV cache
/// [`kv_cache_pre_size`](Qwen3ContractConfig::kv_cache_pre_size) positions up front.
///
/// # Errors
/// Never: a Qwen3's lowering is total.
impl ToStructureConfig for Qwen3ContractConfig {
    type Structure = LmDecoderVariantConfig;

    fn try_to_structure(&self) -> BunsenResult<LmDecoderVariantConfig> {
        Ok(
            LmDecoderVariantConfig::new(self.plain_embedding(), self.lm_head(), self.stack())
                .with_kv_cache_pre_size(self.kv_cache_pre_size),
        )
    }
}

impl LmDecoderMeta for Qwen3ContractConfig {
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

impl LmContractMeta for Qwen3ContractConfig {
    fn tied_head(&self) -> bool {
        self.tied_head
    }

    fn logits_dtype(&self) -> Option<FloatDType> {
        self.logits_dtype
    }

    fn kv_cache_pre_size(&self) -> usize {
        self.kv_cache_pre_size
    }

    /// The first `n` layers; a Qwen3-MoE keeps its pattern, the
    /// [`moe`](Qwen3ContractConfig::moe)'s rules over each layer's index.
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
        blocks::transformers::{
            embedding::TokenTableMeta,
            head::LmHeadMeta,
            mixers::TokenMixerConfig,
            models::language_decoder::{
                LmDecoderModel,
                LmKvForwardHidden,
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
            assert_meta,
            assert_tensors_close,
            cpu_device,
            expect_variant,
        },
    };

    /// A config non-default in every field.
    fn non_default() -> Qwen3ContractConfig {
        Qwen3ContractConfig::new(40, 12, 2, 3, 1, 6, 20)
            .with_rms_eps(1e-5)
            .with_rope_theta(500.0)
            .with_rotary_direction(RotaryDirection::Reverse)
            .with_qk_norm_placement(QkNormPlacement::AfterRope)
            .with_qk_norm_eps(Some(1e-3))
            .with_kv_cache_pre_size(64)
    }

    /// A non-default config's cache pre-size and norm epsilons reach its
    /// structure and its stack.
    #[test]
    fn test_config_reaches_the_stack() {
        let config = non_default();
        let lm = config.to_structure();
        assert_eq!(lm.kv_cache_pre_size, 64);
        assert_eq!(config.kv_cache_config().seq_len, 64);
        let layer = config.layer(false);
        expect_variant!(
            let TokenMixerConfig::Attention(attn) = &layer.attn,
            "an attention layer",
        );
        expect_variant!(
            let Some(BunsenNormalizationConfig::Rms(qk)) = &attn.norm,
            "an RMS QK-norm",
        );
        assert_eq!(qk.epsilon, 1e-3);
        expect_variant!(
            let BunsenNormalizationConfig::Rms(layer_norm) = &layer.norm,
            "an RMS layer norm",
        );
        assert_eq!(layer_norm.epsilon, 1e-5);
    }

    /// A sparse layer of a dense Qwen3 is refused, `Constraint` on its
    /// missing `moe`; a Qwen3-MoE builds one.
    #[test]
    fn test_a_sparse_layer_needs_experts() {
        ErrorMatcher::constraint()
            .message_contains("moe")
            .assert_err(&non_default().try_layer(true));
        let moe = non_default().with_moe(Some(Qwen3SparseMoeConfig::new(4, 2, 8)));
        assert!(matches!(
            moe.try_layer(true).unwrap().mlp,
            TransformerFeedForwardConfig::Moe(_)
        ));
    }

    /// A non-default config and the model built from it answer the meta
    /// alike, and the model has the config's rotary, QK-norm placement and
    /// widths, its head tied by default.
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
        assert_eq!(
            model.decoder.stack.layers[0]
                .attn
                .branch
                .attention()
                .qk_norm,
            QkNormPlacement::AfterRope
        );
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
        assert!(model.decoder.head.is_tied(), "tied by default");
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
        let model: LmDecoderModel = Qwen3ContractConfig::new(40, 12, 1, 3, 1, 6, 20)
            .with_tied_head(false)
            .init(&device);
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
        let model: LmDecoderModel = Qwen3ContractConfig::new(40, 12, 2, 3, 1, 6, 20).init(&device);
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
