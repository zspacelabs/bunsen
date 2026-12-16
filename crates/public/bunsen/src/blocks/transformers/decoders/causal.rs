//! The causal decoder layer.

use alloc::string::{
    String,
    ToString,
};

use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::norm::RmsNormConfig,
    tensor::Device,
};

use crate::{
    blocks::{
        norm::BunsenNormalizationConfig,
        transformers::{
            attention::{
                cross_attention::CrossSides,
                csa::AttentionSides,
            },
            conditioning::{
                AdaptiveScale,
                AdaptiveScaleConfig,
                AdaptiveScaleMeta,
            },
            embedding::RotaryEmbedding,
            mixers::{
                TokenMixer,
                TokenMixerConfig,
            },
            mlp::{
                TransformerFeedForward,
                TransformerFeedForwardConfig,
                TransformerFeedForwardMeta,
            },
            sublayer::{
                NormPlacement,
                ResidualSublayer,
                ResidualSublayerConfig,
            },
        },
    },
    burner::module::{
        CanonicalKeys,
        ModuleInit,
        Rekey,
    },
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
        WithOkOrPanic,
    },
    ops::transformers::{
        attention::KVCache,
        linear_attention::DeltaNetCache,
    },
};

/// The side inputs of a [`CausalDecoderBlock`]'s
/// [`forward_with_caches`](CausalDecoderBlock::forward_with_caches): each one only a block
/// configured for it takes.
#[derive(Debug, Default)]
pub struct DecoderSideInputs {
    /// The condition of a block with an
    /// [`mlp_scale`](CausalDecoderBlock::mlp_scale): `[B, T, D]`, or one that
    /// broadcasts to it.
    pub cond: Option<Tensor<3>>,

    /// The attention's: the value embedding of a block whose attention has a
    /// value residual, and the key padding.
    pub attn: AttentionSides,

    /// A cross-attention block's: its source, and the source tokens each
    /// query sees.
    pub cross: CrossSides,
}

/// Common meta for [`CausalDecoderBlock`] and [`CausalDecoderBlockConfig`].
pub trait CausalDecoderBlockMeta {
    /// Returns the size of the input and output.
    fn d_model(&self) -> usize;
}

/// A decoder layer's names for its parts, as a checkpoint spells them: what
/// [`CausalDecoderBlock::layer_rekey`] maps onto the block's.
///
/// The machinery only: an ecosystem's own key set is its interop's.
///
/// ## Discussion
///
/// - The Llama line's key set is
///   `kits::support::transformers::interop::llama_layer_keys`.
/// - Gemma 2 and 3 name their post-norms `post_attention_layernorm` and
///   `post_feedforward_layernorm` ([`with_post_norms`](Self::with_post_norms)).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecoderLayerKeys {
    /// The attention's input norm.
    pub attn_norm: String,

    /// The feed-forward's input norm.
    pub mlp_norm: String,

    /// The attention's and the feed-forward's output norms, for a block with
    /// post-norms.
    pub post_norms: Option<[String; 2]>,

    /// The attention.
    pub attn: String,

    /// The attention's query, key, value and output projections, under
    /// [`attn`](Self::attn).
    pub attn_projs: [String; 4],
}

impl DecoderLayerKeys {
    /// With post-norms: the attention's and the feed-forward's output norms
    /// (for example `post_attention_layernorm` and
    /// `post_feedforward_layernorm`).
    pub fn with_post_norms(
        self,
        attn_post_norm: impl Into<String>,
        mlp_post_norm: impl Into<String>,
    ) -> Self {
        Self {
            post_norms: Some([attn_post_norm.into(), mlp_post_norm.into()]),
            ..self
        }
    }
}

/// Config for [`CausalDecoderBlock`].
///
/// ## Discussion
///
/// The [`layer_scale`](Self::layer_scale) is timm's `LayerScale`, the
/// [`tanh_gate`](Self::tanh_gate) Flamingo's gated residual, and the
/// [`drop_path`](Self::drop_path) timm's `drop_path`.
#[derive(Config, Debug)]
pub struct CausalDecoderBlockConfig {
    /// The token mixer's config: causal self-attention (a
    /// [`CausalSelfAttentionConfig`](crate::blocks::transformers::attention::csa::CausalSelfAttentionConfig),
    /// `.into()`), or a gated `DeltaNet`.
    pub attn: TokenMixerConfig,

    /// The feed-forward's config.
    pub mlp: TransformerFeedForwardConfig,

    /// The normalization before each sublayer, adapted to the width (its
    /// feature count is set at init).
    #[config(default = "BunsenNormalizationConfig::Rms(RmsNormConfig::new(0))")]
    pub norm: BunsenNormalizationConfig,

    /// Whether the attention's input is normalized; without, the attention
    /// takes the residual stream as it is (for a first layer whose input is
    /// the embedding's norm already).
    #[config(default = true)]
    pub attn_norm: bool,

    /// Where each sublayer's `norm` is: before its branch, inside the
    /// residual (`x + f(norm(x))`, every decoder's); after the residual sum
    /// (`norm(x + f(x))`, post-norm); or after the branch, inside the
    /// residual (`x + norm(f(x))`, res-post-norm). A post-norm block's stack
    /// takes no routes.
    #[config(default = "NormPlacement::Pre")]
    pub norm_placement: NormPlacement,

    /// Whether each sublayer's output is normalized too, by a `norm` of its
    /// own, before it is added to the residual stream: the sandwich.
    #[config(default = false)]
    pub post_norms: bool,

    /// Whether each sublayer's residual is scaled per channel by a learned
    /// layer scale before it is added.
    #[config(default = false)]
    pub layer_scale: bool,

    /// Whether each sublayer's residual is scaled by `tanh(g)` of a learned
    /// scalar `g` of its own, starting at the given value (a gated
    /// residual); `None`, no gate.
    #[config(default = "None")]
    pub tanh_gate: Option<f64>,

    /// Each sublayer's stochastic depth: the probability of dropping its
    /// residual for a whole sample in training; 0, none.
    #[config(default = 0.0)]
    pub drop_path: f64,

    /// A scale on the feed-forward's normalized input, learned from a
    /// conditioning vector the forward pass is handed
    /// ([`forward_with_caches`](CausalDecoderBlock::forward_with_caches)'s condition).
    /// `None` scales nothing.
    #[config(default = "None")]
    pub mlp_scale: Option<AdaptiveScaleConfig>,
}

impl CausalDecoderBlockMeta for CausalDecoderBlockConfig {
    fn d_model(&self) -> usize {
        self.attn.d_model()
    }
}

impl CausalDecoderBlockConfig {
    /// Initializes a [`CausalDecoderBlock`], its mixer at `layer_index`: its
    /// slot in the decode's cache for its kind
    /// ([`TokenMixerConfig::try_init`]).
    ///
    /// Panics on errors.
    pub fn init(
        &self,
        layer_index: usize,
        device: &Device,
    ) -> CausalDecoderBlock {
        self.try_init(layer_index, device).ok_or_panic()
    }

    /// Initializes a [`CausalDecoderBlock`], its mixer at `layer_index`
    /// ([`init`](Self::init)).
    pub fn try_init(
        &self,
        layer_index: usize,
        device: &Device,
    ) -> BunsenResult<CausalDecoderBlock> {
        if self.attn.d_model() != self.mlp.d_model() {
            return Err(ConstraintError::new(
                "CausalDecoderBlockConfig",
                "",
                Rule::Relation {
                    lhs: ("attn.d_model".into(), self.attn.d_model().to_string()),
                    op: "==",
                    rhs: ("mlp.d_model".into(), self.mlp.d_model().to_string()),
                },
            )
            .into());
        }

        let d_model = self.d_model();
        if let Some(scale) = &self.mlp_scale
            && scale.d_model() != d_model
        {
            return Err(ConstraintError::new(
                "CausalDecoderBlockConfig",
                "",
                Rule::Relation {
                    lhs: ("mlp_scale.d_model".into(), scale.d_model().to_string()),
                    op: "==",
                    rhs: ("d_model".into(), d_model.to_string()),
                },
            )
            .into());
        }
        // The sandwich's output norm, where `post_norms` asks for one (a
        // res-post-norm sublayer has its norm there already).
        let sandwich = |c: ResidualSublayerConfig| match self.post_norms {
            true => c.with_post(Some(self.norm.clone())),
            false => c,
        };
        Ok(CausalDecoderBlock {
            attn: sandwich(ResidualSublayerConfig::placed(
                self.norm_placement,
                self.attn_norm.then(|| self.norm.clone()),
            ))
            .with_layer_scale(self.layer_scale)
            .with_tanh_gate(self.tanh_gate)
            .with_drop_path(self.drop_path)
            .try_init(self.attn.try_init(layer_index, device)?, d_model, device)?,
            mlp: sandwich(ResidualSublayerConfig::placed(
                self.norm_placement,
                Some(self.norm.clone()),
            ))
            .with_layer_scale(self.layer_scale)
            .with_tanh_gate(self.tanh_gate)
            .with_drop_path(self.drop_path)
            .try_init(self.mlp.try_init(device)?, d_model, device)?,
            mlp_scale: self
                .mlp_scale
                .as_ref()
                .map(|c| c.try_init(device))
                .transpose()?,
        })
    }
}

/// The decoder-only transformer layer: pre-normalized causal
/// self-attention, then a pre-normalized feed-forward, each residual:
/// `x = x + attn(attn_norm(x)); x = x + mlp(mlp.pre(x))`.
///
/// What tells its users apart is config: the norm
/// ([`BunsenNormalization`](crate::blocks::norm::BunsenNormalization)),
/// the feed-forward ([`TransformerFeedForward`]: a `BunsenMlp` or a gated
/// `SwiGLU`), and the attention's own options (grouped-query heads, QK-norm and
/// where it sits). An [`AdaptiveScale`] on the feed-forward's input conditions
/// the block: `x = x + mlp(mlp.pre(x) * (1 + f(cond)))`.
///
/// Without an [`attn_norm`](CausalDecoderBlockConfig::attn_norm), the
/// attention takes the residual stream as it is, `x = x + attn(x)`.
///
/// With [`post_norms`](CausalDecoderBlockConfig::post_norms), each sublayer's
/// output is normalized before it is added:
/// `x = x + attn_post_norm(attn(attn_norm(x)))`, and the same for the
/// feed-forward: the sandwich.
///
/// With a [`layer_scale`](CausalDecoderBlockConfig::layer_scale), each
/// sublayer's residual is scaled per channel by a learned `γ`:
/// `x = x + γ_attn ⊙ attn(attn_norm(x))`, and the same for the feed-forward.
/// With a [`tanh_gate`](CausalDecoderBlockConfig::tanh_gate), each is scaled
/// by `tanh` of a learned scalar of its own:
/// `x = x + tanh(g_attn) · attn(attn_norm(x))`.
///
/// Its token mixer is attention, or a gated `DeltaNet` ([`TokenMixer`]): a
/// hybrid stack's linear layers, which carry a
/// [`DeltaNetState`](crate::ops::transformers::linear_attention::DeltaNetState)
/// in place of a KV history.
///
/// Built by [`CausalDecoderBlockConfig`], whose `init` also takes the block's
/// layer index: its mixer's slot in the decode's cache for its kind (a
/// shared [`KVCache`]'s layer, or a [`DeltaNetCache`]'s).
///
/// ## Discussion
///
/// - RMS norms, a `ReLU`² `BunsenMlp` and QK-norm after the rotary embedding:
///   nanochat's `Block`. RMS norms, a `SwiGLU` and QK-norm before it: Qwen3's
///   decoder layer.
/// - With an [`AdaptiveScale`]
///   ([`mlp_scale`](CausalDecoderBlockConfig::mlp_scale)): Voxtral Realtime's
///   decoder layer, its delay conditioning.
/// - Without an [`attn_norm`](CausalDecoderBlockConfig::attn_norm):
///   `ModernBERT`'s first layer, whose input is the embedding's norm already.
/// - [`post_norms`](CausalDecoderBlockConfig::post_norms): Gemma 2's and 3's
///   sandwich.
/// - [`norm_placement`](CausalDecoderBlockConfig::norm_placement): post-norm is
///   the original Transformer's encoder layer and Sortformer v2's;
///   res-post-norm is Swin V2's.
/// - [`layer_scale`](CausalDecoderBlockConfig::layer_scale): `CaiT`'s
///   `LayerScale`, and ZONOS3's codec trunk's `attention_scale` and
///   `ffn_scale`.
/// - [`tanh_gate`](CausalDecoderBlockConfig::tanh_gate): Mllama's vision
///   encoder's global layers' `gate_attn` and `gate_ffn`.
#[derive(Module, Debug)]
pub struct CausalDecoderBlock {
    /// The token-mixer sublayer: its input norm (`pre`), if the block has
    /// one, the mixer (`branch`), and its output norm (`post`), if the block
    /// has post-norms.
    pub attn: ResidualSublayer<TokenMixer>,

    /// The feed-forward sublayer: its input norm (`pre`), the feed-forward
    /// (`branch`), and its output norm (`post`), if the block has post-norms.
    pub mlp: ResidualSublayer<TransformerFeedForward>,

    /// The scale on the feed-forward's normalized input, if the block is
    /// conditioned.
    pub mlp_scale: Option<AdaptiveScale>,
}

impl CausalDecoderBlockMeta for CausalDecoderBlock {
    fn d_model(&self) -> usize {
        self.attn.branch.d_model()
    }
}

impl crate::burner::module::InputDTypes for CausalDecoderBlock {
    /// Its attention's: the residual stream is in it.
    fn preferred_dtype(&self) -> burn::tensor::FloatDType {
        crate::burner::module::InputDTypes::preferred_dtype(&self.attn.branch)
    }
}

impl crate::burner::module::ResultDType for CausalDecoderBlock {
    /// Its own: the residual stream's.
    fn result_dtype(
        &self,
        _input: burn::tensor::FloatDType,
    ) -> burn::tensor::FloatDType {
        crate::burner::module::InputDTypes::preferred_dtype(self)
    }
}

impl CausalDecoderBlock {
    /// A checkpoint's decoder-layer names onto this block's, relative to it:
    /// `keys`' two norms, the attention's and the feed-forward's, and with
    /// post-norms their output norms; the attention's projections, and the
    /// rest of the attention (QK-norms) under `attn`; the feed-forward's
    /// projections as they are.
    pub fn layer_rekey(keys: &DecoderLayerKeys) -> Rekey {
        let attn = &keys.attn;
        let [q, k, v, o] = &keys.attn_projs;
        let mut rekey = Rekey::keep_rest()
            .rename(format!("{}.", keys.attn_norm), "attn_norm.")
            .rename(format!("{}.", keys.mlp_norm), "mlp_norm.");
        if let Some([attn_post, mlp_post]) = &keys.post_norms {
            rekey = rekey
                .rename(format!("{attn_post}."), "attn_post_norm.")
                .rename(format!("{mlp_post}."), "mlp_post_norm.");
        }
        rekey
            .rename(format!("{attn}.{q}."), "attn.c_q.")
            .rename(format!("{attn}.{k}."), "attn.c_k.")
            .rename(format!("{attn}.{v}."), "attn.c_v.")
            .rename(format!("{attn}.{o}."), "attn.c_proj.")
            .rename(format!("{attn}."), "attn.")
    }

    /// The attention's input: `x` through the attention's norm, or as it is
    /// without one.
    pub fn attn_input(
        &self,
        x: Tensor<3>,
    ) -> Tensor<3> {
        self.attn.branch_input(x)
    }

    /// Forward Pass.
    ///
    /// # Usage Note
    /// - this block norms each sub-layer's input, not the residual stream.
    /// - this block does not norm on output.
    ///
    /// # Arguments
    /// - `input`: a `[B, T, D]` input.
    /// - `r_emb`: a `[1, T, 1, D/2]` embedding.
    /// - `kv_cache`: optional KV cache.
    ///
    /// # Returns
    /// - the `[B, T, D]` block output: `input` plus the attention and
    ///   feed-forward updates.
    ///
    /// # Panics
    /// If the block is conditioned (it has an
    /// [`mlp_scale`](Self::mlp_scale)): that needs
    /// [`forward_with_caches`](Self::forward_with_caches)'s condition.
    pub fn forward(
        &self,
        input: Tensor<3>,
        r_emb: &RotaryEmbedding,
        kv_cache: &mut Option<&mut KVCache>,
    ) -> Tensor<3> {
        self.forward_with_caches(input, r_emb, kv_cache, None, DecoderSideInputs::default())
    }

    /// Forward Pass, with every side input a configured block takes, through
    /// the decode's caches of both kinds: the KV cache an attention layer
    /// reads and writes, and the [`DeltaNetCache`] a linear-attention layer
    /// does. Without either, a layer starts the sequence at `input` and keeps
    /// nothing.
    ///
    /// # Arguments
    /// - `input`: a `[B, T, D]` input.
    /// - `r_emb`: a `[1, T, 1, D/2]` embedding.
    /// - `kv_cache`, `linear`: the decode's caches, if any.
    /// - `sides`: the condition of a block with an
    ///   [`mlp_scale`](Self::mlp_scale), and the attention's side inputs.
    ///
    /// # Returns
    /// - the `[B, T, D]` block output.
    ///
    /// # Panics
    /// If a side input is given to a block that does not take it, or withheld
    /// from one that does; if a linear-attention block is given a KV cache
    /// without a [`DeltaNetCache`] (a decode that would lose its state), or a
    /// side input (value embeddings and key padding are attention's).
    pub fn forward_with_caches(
        &self,
        input: Tensor<3>,
        r_emb: &RotaryEmbedding,
        kv_cache: &mut Option<&mut KVCache>,
        linear: Option<&mut DeltaNetCache>,
        sides: DecoderSideInputs,
    ) -> Tensor<3> {
        #[cfg(any(debug_assertions, test))]
        crate::burner::module::assert_input_dtype(self, input.dtype(), "causal decoder block");
        #[cfg(any(debug_assertions, test))]
        let [b, t] = crate::contracts::unpack_shape_contract!(
            ["B", "T", "D"],
            &input.dims(),
            &["B", "T"],
            &[("D", self.d_model())]
        );
        let DecoderSideInputs { cond, attn, cross } = sides;
        if let Some(mixer) = self.attn.branch.as_cross()
            && !mixer.has_source(kv_cache, &cross)
        {
            // A cross-attention layer with nothing to attend (a text-only
            // input) is skipped whole, its feed-forward too.
            assert!(
                cross.visible.is_none(),
                "a cross-attention visibility mask with no source"
            );
            return input;
        }
        // Under a cross-attention mixer, a query that sees no source token
        // takes a feed-forward update only if the mixer says so.
        let seen = match self.attn.branch.as_cross() {
            Some(mixer) if !mixer.blind_feed_forward => cross.seen_rows(),
            _ => None,
        };
        let x = self.attn.residual_update_with(input, |mixer, z| {
            Self::run_mixer(mixer, z, r_emb, kv_cache, linear, attn, cross)
        });
        let y = self.mlp.residual_update_with(x, |mlp, h| {
            let r = self.run_mlp(mlp, h, cond);
            match &seen {
                Some(seen) => {
                    let dtype = r.dtype();
                    r * seen.clone().float().cast(dtype)
                }
                None => r,
            }
        });
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["B", "T", "D"],
            &y.dims(),
            &[("B", b), ("T", t), ("D", self.d_model())]
        );
        y
    }

    /// The token mixer's update, without the add: `post(mixer(pre(x)))`, `x`
    /// the stream after the attention sublayer's `input` norm. What a stack
    /// that routes its sublayers' inputs itself (attention residuals) reads
    /// from the block; [`forward_with_caches`](Self::forward_with_caches)
    /// adds it to the stream.
    ///
    /// # Arguments
    /// - `x`: a `[B, T, D]` input.
    /// - `r_emb`: the rotary embedding for its positions.
    /// - `kv_cache`, `linear`: the decode's caches, as
    ///   [`forward_with_caches`](Self::forward_with_caches) takes them.
    /// - `sides`: an attention mixer's value embedding and key padding.
    ///
    /// # Returns
    /// - the `[B, T, D]` update.
    ///
    /// # Panics
    /// As [`forward_with_caches`](Self::forward_with_caches).
    pub fn attn_residual(
        &self,
        x: Tensor<3>,
        r_emb: &RotaryEmbedding,
        kv_cache: &mut Option<&mut KVCache>,
        linear: Option<&mut DeltaNetCache>,
        sides: AttentionSides,
    ) -> Tensor<3> {
        #[cfg(any(debug_assertions, test))]
        let [b, t] = crate::contracts::unpack_shape_contract!(
            ["B", "T", "D"],
            &x.dims(),
            &["B", "T"],
            &[("D", self.d_model())]
        );
        let r = self.attn.residual(x, |mixer, z| {
            Self::run_mixer(
                mixer,
                z,
                r_emb,
                kv_cache,
                linear,
                sides,
                CrossSides::default(),
            )
        });
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["B", "T", "D"],
            &r.dims(),
            &[("B", b), ("T", t), ("D", self.d_model())]
        );
        r
    }

    /// The feed-forward's update, without the add: `post(mlp(pre(x)))`,
    /// with a conditioned block's scale on the feed-forward's input.
    ///
    /// # Arguments
    /// - `x`: a `[B, T, D]` input.
    /// - `cond`: the condition of a block with an
    ///   [`mlp_scale`](Self::mlp_scale), else `None`.
    ///
    /// # Returns
    /// - the `[B, T, D]` update.
    ///
    /// # Panics
    /// If `cond` is given to a block without a scale, or withheld from one
    /// with a scale.
    pub fn mlp_residual(
        &self,
        x: Tensor<3>,
        cond: Option<Tensor<3>>,
    ) -> Tensor<3> {
        #[cfg(any(debug_assertions, test))]
        let [b, t] = crate::contracts::unpack_shape_contract!(
            ["B", "T", "D"],
            &x.dims(),
            &["B", "T"],
            &[("D", self.d_model())]
        );
        let r = self.mlp.residual(x, |mlp, h| self.run_mlp(mlp, h, cond));
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["B", "T", "D"],
            &r.dims(),
            &[("B", b), ("T", t), ("D", self.d_model())]
        );
        r
    }

    /// The token mixer on its normalized input `z`, through the cache of its
    /// kind.
    fn run_mixer(
        mixer: &TokenMixer,
        z: Tensor<3>,
        r_emb: &RotaryEmbedding,
        kv_cache: &mut Option<&mut KVCache>,
        linear: Option<&mut DeltaNetCache>,
        sides: AttentionSides,
        cross: CrossSides,
    ) -> Tensor<3> {
        assert!(
            cross.is_empty() || mixer.as_cross().is_some(),
            "a cross-attention source for a block that does not cross-attend"
        );
        match mixer {
            TokenMixer::Attention(attn) => attn.forward_with(z, r_emb, kv_cache, sides),
            TokenMixer::Cross(attn) => {
                assert!(
                    sides.value_embed.is_none()
                        && sides.key_valid.is_none()
                        && sides.visible.is_none(),
                    "a cross-attention block takes no value embedding or key padding"
                );
                let _ = (r_emb, linear);
                attn.forward(z, kv_cache, cross)
            }
            TokenMixer::GatedDeltaNet(net) => {
                assert!(
                    sides.value_embed.is_none()
                        && sides.key_valid.is_none()
                        && sides.visible.is_none(),
                    "a linear-attention block takes no value embedding or key padding"
                );
                assert!(
                    kv_cache.is_none() || linear.is_some(),
                    "a linear-attention block decodes through a DeltaNetCache"
                );
                net.forward(z, linear.map(|cache| cache.layer_mut(net.layer_index)))
            }
            TokenMixer::Window(attn) => {
                assert!(
                    sides.value_embed.is_none()
                        && sides.key_valid.is_none()
                        && sides.visible.is_none()
                        && kv_cache.is_none(),
                    "a window-attention block takes no side inputs and no cache"
                );
                let _ = (r_emb, linear);
                attn.forward(z)
            }
        }
    }

    /// The feed-forward on its normalized input `h`, scaled first under an
    /// [`mlp_scale`](Self::mlp_scale).
    fn run_mlp(
        &self,
        mlp: &TransformerFeedForward,
        h: Tensor<3>,
        cond: Option<Tensor<3>>,
    ) -> Tensor<3> {
        let h = match (&self.mlp_scale, cond) {
            (None, None) => h,
            (Some(scale), Some(cond)) => scale.forward(h, cond),
            (None, Some(_)) => panic!("a condition for a block without an mlp_scale"),
            (Some(_), None) => panic!("a block with an mlp_scale needs its condition"),
        };
        mlp.forward(h)
    }
}

impl CanonicalKeys for CausalDecoderBlock {
    fn canonical_rekey(&self) -> Rekey {
        // Each sublayer is a `ResidualSublayer`: its norm is its `pre`, or
        // its `out` after the sum, or its `post` on a res-post-norm block
        // (which has neither); its output norm its `post`, its module its
        // `branch`, its layer scale its `scale`, its gate its `gate`.
        let norm = |out: bool, pre: bool, post: bool| match (out, pre, post) {
            (true, ..) => "out.",
            (false, false, true) => "post.",
            _ => "pre.",
        };
        let (attn_norm, mlp_norm) = (
            norm(
                self.attn.out.is_some(),
                self.attn.pre.is_some(),
                self.attn.post.is_some(),
            ),
            norm(
                self.mlp.out.is_some(),
                self.mlp.pre.is_some(),
                self.mlp.post.is_some(),
            ),
        );
        Rekey::keep_rest()
            .exact("attn_layer_scale", "attn.scale")
            .exact("mlp_layer_scale", "mlp.scale")
            .exact("attn_gate", "attn.gate")
            .exact("mlp_gate", "mlp.gate")
            .rename("attn_norm.", format!("attn.{attn_norm}"))
            .rename("attn_post_norm.", "attn.post.")
            .rename("attn.", "attn.branch.")
            .rename("mlp_norm.", format!("mlp.{mlp_norm}"))
            .rename("mlp_post_norm.", "mlp.post.")
            .rename("mlp.", "mlp.branch.")
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        module::Param,
        tensor::{
            Distribution,
            Tolerance,
        },
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            mlp::BunsenMlpConfig,
            norm::BunsenNormalization,
            transformers::{
                attention::csa::{
                    AttentionMask,
                    CausalSelfAttentionConfig,
                    CausalSelfAttentionMeta,
                },
                embedding::RotaryEmbeddingConfig,
            },
        },
        burner::module::testing::assert_rekeys,
        contracts::assert_shape_contract,
        errors::testing::ErrorMatcher,
        support::testing::{
            ROUNDING,
            assert_tensors_close,
            cpu_device,
            expect_variant,
            guarded_performance_device,
            seeded_tensor,
        },
    };

    /// The block config reports its attention's and MLP's meta, and the block
    /// built from it its `d_model`.
    #[test]
    #[serial]
    fn test_gpt_block_config() {
        let (device, _memory) = guarded_performance_device();

        let d_model = 1024;
        let n_heads = 128;
        let n_kv_heads = 64;

        let config = CausalDecoderBlockConfig::new(
            CausalSelfAttentionConfig::new(n_heads, n_kv_heads, d_model).into(),
            BunsenMlpConfig::expansion(d_model, 4).into(),
        );
        assert_eq!(config.d_model(), d_model);
        assert_eq!(config.attn.d_model(), d_model);
        assert_eq!(config.attn.attention().n_heads(), n_heads);
        assert_eq!(config.attn.attention().n_kv_heads(), n_kv_heads);

        assert_eq!(TransformerFeedForwardMeta::d_model(&config.mlp), d_model);

        let layer_index = 12;
        let block: CausalDecoderBlock = config.init(layer_index, &device);

        assert_eq!(block.d_model(), d_model);
    }

    /// A block's forward keeps the `[B, T, D]` shape of its input.
    #[test]
    #[serial]
    fn test_gpt_block_forward() {
        let (device, _memory) = guarded_performance_device();

        let batch = 2;
        let seq_len = 10;

        let d_model = 1024;
        let n_heads = 128;
        let n_kv_heads = 64;
        let layer_index = 12;

        let config = CausalDecoderBlockConfig::new(
            CausalSelfAttentionConfig::new(n_heads, n_kv_heads, d_model).into(),
            BunsenMlpConfig::expansion(d_model, 4).into(),
        );

        let block: CausalDecoderBlock = config.init(layer_index, &device);

        let input = seeded_tensor(
            101,
            [batch, seq_len, d_model],
            Distribution::Default,
            &device,
        );

        let r_emb = RotaryEmbeddingConfig::new(seq_len, block.attn.branch.attention().head_dim())
            .init(&device);
        let mut kv_cache: Option<&mut KVCache> = None;

        let output = block.forward(input.clone(), &r_emb, &mut kv_cache);
        assert_shape_contract!(
            ["B", "T", "D"],
            &output.dims(),
            &[("B", batch), ("T", seq_len), ("D", d_model)]
        );
    }

    /// Without an attention norm, the block holds none (its record has no
    /// `attn_norm` keys), and its attention takes the residual stream as it
    /// is: `x = x + attn(x); x = x + mlp(mlp.pre(x))`.
    #[test]
    #[serial]
    fn test_block_without_an_attn_norm() {
        let device = cpu_device();
        let [batch, seq_len, d_model] = [2, 5, 16];
        let config = CausalDecoderBlockConfig::new(
            CausalSelfAttentionConfig::new(4, 2, d_model).into(),
            BunsenMlpConfig::expansion(d_model, 4).into(),
        );
        assert!(config.init(0, &device).attn.pre.is_some());
        let block: CausalDecoderBlock = config.with_attn_norm(false).init(0, &device);
        assert!(block.attn.pre.is_none());
        #[cfg(feature = "store")]
        {
            use burn::store::ModuleSnapshot;

            let paths: Vec<String> = block
                .collect(None, None, false)
                .into_iter()
                .map(|t| t.name)
                .collect();
            assert!(
                paths.iter().all(|p| !p.starts_with("attn_norm")),
                "{paths:?}"
            );
            assert!(paths.iter().any(|p| p.starts_with("mlp.pre")), "{paths:?}");
        }

        let r_emb = RotaryEmbeddingConfig::new(seq_len, block.attn.branch.attention().head_dim())
            .init(&device);
        let input =
            seeded_tensor::<3>(2, [batch, seq_len, d_model], Distribution::Default, &device);
        let x = input.clone()
            + block
                .attn
                .branch
                .attention()
                .forward(input.clone(), &r_emb, &mut None);
        let expected = x.clone()
            + block
                .mlp
                .branch
                .forward(block.mlp.pre.as_ref().unwrap().forward(x));
        let output = block.forward(input, &r_emb, &mut None);
        assert_tensors_close(&output, &expected, ROUNDING);
    }

    /// The block adds each sub-layer's output back to its input:
    /// `x = x + attn(attn_norm(x)); x = x + mlp(mlp.pre(x))`.
    #[test]
    #[serial]
    fn test_gpt_block_adds_sublayers_to_residual() {
        let (device, _memory) = guarded_performance_device();

        let [batch, seq_len, d_model] = [2, 5, 32];
        let config = CausalDecoderBlockConfig::new(
            CausalSelfAttentionConfig::new(4, 2, d_model).into(),
            BunsenMlpConfig::expansion(d_model, 4).into(),
        );
        let mut block: CausalDecoderBlock = config.init(0, &device);
        let r_emb = RotaryEmbeddingConfig::new(seq_len, block.attn.branch.attention().head_dim())
            .init(&device);
        let input =
            seeded_tensor::<3>(1, [batch, seq_len, d_model], Distribution::Default, &device);

        // With the MLP's output projection zeroed, the block is
        // `x + attn(norm(x))`.
        expect_variant!(
            let TransformerFeedForward::Mlp(mlp) = &mut block.mlp.branch,
            "an Mlp feed-forward",
        );
        mlp.linear2.weight = Param::from_tensor(mlp.linear2.weight.val().zeros_like());
        let attn = block.attn.branch.attention().forward(
            block.attn_input(input.clone()),
            &r_emb,
            &mut None,
        );
        let output = block.forward(input.clone(), &r_emb, &mut None);
        assert_tensors_close(&output, &(input.clone() + attn), ROUNDING);

        // With the attention's output projection zeroed too, the block is the
        // identity.
        block.attn.branch.attention_mut().c_proj.weight = Param::from_tensor(
            block
                .attn
                .branch
                .attention()
                .c_proj
                .weight
                .val()
                .zeros_like(),
        );
        let output = block.forward(input.clone(), &r_emb, &mut None);
        assert_tensors_close(&output, &input, ROUNDING);
    }

    /// A block with post-norms normalizes each sublayer's output before it
    /// adds it: `x = x + attn_post_norm(attn(attn_norm(x)))`, then
    /// `x = x + mlp.post(mlp(mlp.pre(x)))`.
    #[test]
    #[serial]
    fn test_post_norms_sandwich_each_sublayer() {
        let device = cpu_device();
        let [batch, seq_len, d_model] = [2, 5, 16];
        let config = CausalDecoderBlockConfig::new(
            CausalSelfAttentionConfig::new(4, 2, d_model).into(),
            crate::blocks::mlp::BunsenGatedMlpConfig::new(d_model, 24).into(),
        );
        assert!(config.init(0, &device).attn.post.is_none());
        assert!(config.init(0, &device).mlp.post.is_none());

        let mut block: CausalDecoderBlock = config.with_post_norms(true).init(0, &device);
        // Distinct gains, so a norm in the wrong place shows.
        for (seed, norm) in [
            (3, block.attn.pre.as_mut().expect("an attention norm")),
            (4, block.attn.post.as_mut().expect("a post-norm")),
            (5, block.mlp.pre.as_mut().expect("a pre-norm")),
            (6, block.mlp.post.as_mut().expect("a post-norm")),
        ] {
            expect_variant!(let BunsenNormalization::Rms(rms) = norm, "an RMS norm");
            rms.gamma = Param::from_tensor(seeded_tensor::<1>(
                seed,
                [d_model],
                Distribution::Uniform(0.5, 1.5),
                &device,
            ));
        }
        let r_emb = RotaryEmbeddingConfig::new(seq_len, block.attn.branch.attention().head_dim())
            .init(&device);
        let input =
            seeded_tensor::<3>(1, [batch, seq_len, d_model], Distribution::Default, &device);

        let post =
            |norm: &Option<BunsenNormalization>, x| norm.as_ref().expect("a post-norm").forward(x);
        let x = input.clone()
            + post(
                &block.attn.post,
                block.attn.branch.attention().forward(
                    block.attn_input(input.clone()),
                    &r_emb,
                    &mut None,
                ),
            );
        let expected = x.clone()
            + post(
                &block.mlp.post,
                block
                    .mlp
                    .branch
                    .forward(block.mlp.pre.as_ref().unwrap().forward(x)),
            );
        let output = block.forward(input, &r_emb, &mut None);
        assert_tensors_close(&output, &expected, ROUNDING);
    }

    /// A layer scale on each sublayer: both get one, starting at ones, at
    /// the canonical names `attn_layer_scale` and `mlp_layer_scale`; none
    /// without it.
    #[test]
    #[serial]
    fn test_layer_scales() {
        let device = cpu_device();
        let config = CausalDecoderBlockConfig::new(
            CausalSelfAttentionConfig::new(4, 2, 16).into(),
            crate::blocks::mlp::BunsenGatedMlpConfig::new(16, 24).into(),
        );
        let plain = config.init(0, &device);
        assert!(plain.attn.scale.is_none() && plain.mlp.scale.is_none());
        let block: CausalDecoderBlock = config.with_layer_scale(true).init(0, &device);
        for scale in [&block.attn.scale, &block.mlp.scale] {
            assert_eq!(scale.as_ref().expect("a layer scale").dims(), [16]);
        }
        let rekey = block.canonical_rekey();
        assert_eq!(
            rekey.apply("attn_layer_scale").as_deref(),
            Some("attn.scale")
        );
        assert_eq!(rekey.apply("mlp_layer_scale").as_deref(), Some("mlp.scale"));
        assert_eq!(
            rekey.apply("attn.c_q.weight").as_deref(),
            Some("attn.branch.c_q.weight")
        );
    }

    /// A gate on each sublayer: both get a `[1]` scalar of their own,
    /// starting at the configured value, at the canonical names `attn_gate`
    /// and `mlp_gate`; none without it.
    #[test]
    #[serial]
    fn test_tanh_gates() {
        let device = cpu_device();
        let config = CausalDecoderBlockConfig::new(
            CausalSelfAttentionConfig::new(4, 2, 16).into(),
            crate::blocks::mlp::BunsenGatedMlpConfig::new(16, 24).into(),
        );
        let plain = config.init(0, &device);
        assert!(plain.attn.gate.is_none() && plain.mlp.gate.is_none());
        let block: CausalDecoderBlock = config.with_tanh_gate(Some(0.25)).init(0, &device);
        for gate in [&block.attn.gate, &block.mlp.gate] {
            let gate = gate.as_ref().expect("a gate");
            assert_eq!(gate.dims(), [1]);
            gate.val().into_data().assert_eq(
                &Tensor::<1>::from_floats([0.25], &device).into_data(),
                false,
            );
        }
        let rekey = block.canonical_rekey();
        assert_eq!(rekey.apply("attn_gate").as_deref(), Some("attn.gate"));
        assert_eq!(rekey.apply("mlp_gate").as_deref(), Some("mlp.gate"));
    }

    /// With post norms named, `layer_rekey` maps each of the four norms to its
    /// slot, alongside the attention and MLP keys.
    #[test]
    fn test_layer_rekey_with_post_norms() {
        let rekey = CausalDecoderBlock::layer_rekey(
            &DecoderLayerKeys {
                attn_norm: "input_layernorm".into(),
                mlp_norm: "pre_feedforward_layernorm".into(),
                post_norms: None,
                attn: "self_attn".into(),
                attn_projs: ["q_proj", "k_proj", "v_proj", "o_proj"].map(String::from),
            }
            .with_post_norms("post_attention_layernorm", "post_feedforward_layernorm"),
        );
        assert_rekeys(
            &rekey,
            [
                ("input_layernorm.weight", "attn_norm.weight"),
                ("post_attention_layernorm.weight", "attn_post_norm.weight"),
                ("pre_feedforward_layernorm.weight", "mlp_norm.weight"),
                ("post_feedforward_layernorm.weight", "mlp_post_norm.weight"),
                ("self_attn.q_proj.weight", "attn.c_q.weight"),
                ("self_attn.q_norm.weight", "attn.q_norm.weight"),
                ("mlp.gate_proj.weight", "mlp.gate_proj.weight"),
            ],
        );
    }

    /// A post-norm block normalizes after each residual sum:
    /// `x = attn.out(x + attn(x))`, then `x = mlp.out(x + mlp(x))`; its
    /// canonical names put each norm in its `out` slot.
    #[test]
    #[serial]
    fn test_post_norm_block_normalizes_each_sum() {
        let device = cpu_device();
        let [batch, seq_len, d_model] = [2, 5, 16];
        let mut block: CausalDecoderBlock = CausalDecoderBlockConfig::new(
            CausalSelfAttentionConfig::new(4, 2, d_model)
                .with_mask(AttentionMask::Bidirectional)
                .into(),
            crate::blocks::mlp::BunsenGatedMlpConfig::new(d_model, 24).into(),
        )
        .with_norm_placement(NormPlacement::Post)
        .init(0, &device);
        assert!(block.attn.pre.is_none() && block.mlp.pre.is_none());
        for (seed, norm) in [
            (3, block.attn.out.as_mut().expect("an attention norm")),
            (4, block.mlp.out.as_mut().expect("a feed-forward norm")),
        ] {
            expect_variant!(let BunsenNormalization::Rms(rms) = norm, "an RMS norm");
            rms.gamma = Param::from_tensor(seeded_tensor::<1>(
                seed,
                [d_model],
                Distribution::Uniform(0.5, 1.5),
                &device,
            ));
        }
        let r_emb = RotaryEmbeddingConfig::new(seq_len, block.attn.branch.attention().head_dim())
            .init(&device);
        let input =
            seeded_tensor::<3>(1, [batch, seq_len, d_model], Distribution::Default, &device);

        let out = |norm: &Option<BunsenNormalization>, x| norm.as_ref().unwrap().forward(x);
        let x = out(
            &block.attn.out,
            input.clone()
                + block
                    .attn
                    .branch
                    .attention()
                    .forward(input.clone(), &r_emb, &mut None),
        );
        let expected = out(&block.mlp.out, x.clone() + block.mlp.branch.forward(x));
        assert_tensors_close(
            &block.forward(input, &r_emb, &mut None),
            &expected,
            Tolerance::default(),
        );

        let canonical = block.canonical_rekey();
        assert_rekeys(
            &canonical,
            [
                ("attn_norm.gamma", "attn.out.gamma"),
                ("mlp_norm.gamma", "mlp.out.gamma"),
                ("attn.c_q.weight", "attn.branch.c_q.weight"),
            ],
        );
    }

    fn conditioned(d_model: usize) -> CausalDecoderBlockConfig {
        CausalDecoderBlockConfig::new(
            CausalSelfAttentionConfig::new(4, 2, d_model)
                .with_norm(None)
                .into(),
            crate::blocks::mlp::BunsenGatedMlpConfig::new(d_model, 24).into(),
        )
        .with_mlp_scale(Some(AdaptiveScaleConfig::new(d_model, 4)))
    }

    /// A conditioned block scales its feed-forward's normalized input:
    /// `x = x + attn(attn_norm(x)); x = x + mlp(mlp.pre(x) * (1 + f(cond)))`.
    #[test]
    #[serial]
    fn test_conditioned_block_scales_the_mlp_input() {
        let device = cpu_device();
        let [batch, seq_len, d_model] = [2, 5, 16];
        let block: CausalDecoderBlock = conditioned(d_model).init(0, &device);
        let scale = block.mlp_scale.as_ref().expect("a conditioned block");
        let r_emb = RotaryEmbeddingConfig::new(seq_len, block.attn.branch.attention().head_dim())
            .init(&device);
        let input =
            seeded_tensor::<3>(1, [batch, seq_len, d_model], Distribution::Default, &device);
        let cond = seeded_tensor::<3>(2, [1, 1, d_model], Distribution::Default, &device);

        let x = input.clone()
            + block.attn.branch.attention().forward(
                block.attn_input(input.clone()),
                &r_emb,
                &mut None,
            );
        let expected = x.clone()
            + block
                .mlp
                .branch
                .forward(scale.forward(block.mlp.pre.as_ref().unwrap().forward(x), cond.clone()));
        let output = block.forward_with_caches(
            input,
            &r_emb,
            &mut None,
            None,
            DecoderSideInputs {
                cond: Some(cond),
                ..Default::default()
            },
        );
        assert_tensors_close(&output, &expected, ROUNDING);
    }

    /// A conditioned block run without its condition panics.
    #[test]
    #[serial]
    #[should_panic(expected = "needs its condition")]
    fn test_conditioned_block_needs_its_condition() {
        let device = cpu_device();
        let block: CausalDecoderBlock = conditioned(16).init(0, &device);
        let r_emb =
            RotaryEmbeddingConfig::new(3, block.attn.branch.attention().head_dim()).init(&device);
        let _ = block.forward(Tensor::zeros([1, 3, 16], &device), &r_emb, &mut None);
    }

    /// The scale's width must be the block's.
    #[test]
    #[serial]
    fn test_conditioned_block_width() {
        let device = cpu_device();
        ErrorMatcher::constraint()
            .message_contains("mlp_scale.d_model")
            .assert_err(
                &conditioned(16)
                    .with_mlp_scale(Some(AdaptiveScaleConfig::new(8, 4)))
                    .try_init(0, &device),
            );
    }
}
