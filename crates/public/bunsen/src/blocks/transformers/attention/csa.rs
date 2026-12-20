//! # Causal Self-Attention
//!
//! ## Discussion
//!
//! The options here follow the attention layers of several model families:
//!
//! - Qwen3-ASR's audio encoder attends within blocks
//!   ([`AttentionMask::Blocks`]).
//! - Qwen3's heads are wider than `d_model / n_heads`: 16 heads of 128 over a
//!   1024-wide model (a [`CausalSelfAttentionConfig`] `head_dim` of 128). Qwen3
//!   normalizes its queries and keys before the rotary embedding
//!   ([`QkNormPlacement::BeforeRope`]); `nanochat` after it
//!   ([`QkNormPlacement::AfterRope`]). `OLMoE` normalizes each projection over
//!   its whole width, its heads together, before splitting it into heads
//!   ([`QkNormPlacement::Projection`]).
//! - Whisper-family stacks bias their queries and values but not their keys (a
//!   `key_bias` of `Some(false)` under a `qkv_bias`).
//! - `ModernBERT`'s `local_attention` of 128 (±64) is a
//!   [`sliding_window`](CausalSelfAttentionConfig::sliding_window) of 65.
//! - Gemma's score scale is `query_pre_attn_scalar^-0.5`, which need not be the
//!   head width's; nanochat's 2026 gain `g` on the queries and keys is a
//!   [`score_scale`](CausalSelfAttentionConfig::score_scale) of `g² / sqrt(d)`.
//!   Gemma 2 soft-caps its scores at 50
//!   ([`attn_softcap`](CausalSelfAttentionConfig::attn_softcap)).
//! - `BEiT3`'s sub-LN is an
//!   [`output_norm`](CausalSelfAttentionConfig::output_norm).
//! - ZONOS3's `temp` is a
//!   [`query_gain`](CausalSelfAttentionConfig::query_gain).
//! - `CaiT`'s attention mixes its heads' scores before the softmax and their
//!   weights after it
//!   ([`talking_heads`](CausalSelfAttentionConfig::talking_heads)).
//! - `BEiT`'s attention adds a per-head relative position bias over its patch
//!   grid and class token (a
//!   [`position_bias`](CausalSelfAttentionConfig::position_bias)).
//! - Qwen3.5's `attn_output_gate` is [`AttentionOutputGate::Elementwise`];
//!   ZONOS3's `gater` (`qwen_gating_style: headwise`) is
//!   [`AttentionOutputGate::Headwise`]; Olmicro's `attn_gate` is
//!   [`AttentionOutputGate::ElementwiseProjected`].

use alloc::format;

use burn::{
    Tensor,
    config::Config,
    module::{
        Module,
        Param,
    },
    nn::{
        Initializer,
        Linear,
        LinearConfig,
        norm::RmsNormConfig,
    },
    prelude::{
        Bool,
        Int,
        s,
    },
    tensor::{
        Device,
        FloatDType,
    },
};
// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

use crate::{
    blocks::{
        norm::{
            BunsenNormalization,
            BunsenNormalizationConfig,
        },
        transformers::{
            attention::{
                position_bias::{
                    GridPositionBias,
                    GridPositionBiasConfig,
                },
                talking_heads::TalkingHeads,
            },
            embedding::RotaryEmbedding,
        },
    },
    burner::{
        module::ModuleInit,
        tensor::Widening,
    },
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
        WithOkOrPanic,
    },
    ops::transformers::attention::{
        KVCache,
        ScaledDotProductAttentionOptions,
        causal_window_visible,
        scaled_dot_product_attention,
        sdpa_attn_weight,
        two_sided_window_visible,
        window_block_mask,
    },
};

/// Common meta for [`CausalSelfAttention`] and [`CausalSelfAttentionConfig`].
pub trait CausalSelfAttentionMeta {
    /// Returns the size of the input and output.
    fn d_model(&self) -> usize;

    /// Returns the number of heads.
    fn n_heads(&self) -> usize;

    /// Returns the number of KV heads.
    fn n_kv_heads(&self) -> usize;

    /// Returns the size of each head.
    fn head_dim(&self) -> usize {
        self.d_model() / self.n_heads()
    }

    /// Group Query Attention.
    fn gqa_enabled(&self) -> bool {
        self.n_heads() != self.n_kv_heads()
    }
}

/// Which keys a [`CausalSelfAttention`]'s query sees.
///
/// Each mode is the attention's own: the config names it, and the attention
/// builds its mask. A mask no mode describes would be a caller's
/// `[T_q, T_kv]` mask handed in beside the input ([`AttentionSides`],
/// intersected with the mode's); no model needs one yet, so there is none.
#[derive(Config, Copy, Debug, PartialEq, Eq)]
pub enum AttentionMask {
    /// The keys at and before its own position: a decoder's attention.
    Causal,

    /// Every key, the ones after its position too: an encoder's attention,
    /// over a whole input at once (it takes no KV cache). Under a sliding
    /// window, the window is two-sided.
    Bidirectional,

    /// The keys of its own block, the input cut into blocks of `window`
    /// positions (the last one short when `window` does not divide the
    /// length): an encoder's windowed attention ([`window_block_mask`]). Like
    /// [`Bidirectional`](Self::Bidirectional), it takes no KV cache; it
    /// takes no sliding window.
    Blocks {
        /// The positions of one block.
        window: usize,
    },
}

/// What a [`CausalSelfAttention`]'s
/// [`forward_with`](CausalSelfAttention::forward_with) takes beside its
/// input; each only an attention configured for it takes.
#[derive(Debug, Default)]
pub struct AttentionSides {
    /// The `[B, T, H_kv * head_dim]` value embedding of the input's tokens,
    /// for an attention with a value residual.
    pub value_embed: Option<Tensor<3>>,

    /// `[B, T]`, true at the positions that are not padding: a padding key
    /// is attended to by no query (a padding query's output means nothing).
    pub key_valid: Option<Tensor<2, Bool>>,

    /// `[B, T, T]`, true at the keys each query sees, beside the mask mode's
    /// and the key padding's: an encoder's own per-item masking, over a whole
    /// input at once (it takes no KV cache).
    pub visible: Option<Tensor<3, Bool>>,
}

/// Config for [`CausalSelfAttention`].
///
/// ## Discussion
///
/// [`output_norm`](Self::output_norm) is timm's `scale_norm`.
#[derive(Config, Debug)]
pub struct CausalSelfAttentionConfig {
    /// Number of Heads.
    pub n_heads: usize,

    /// Number of KV Heads.
    pub n_kv_heads: usize,

    /// Embedding Size.
    pub d_model: usize,

    /// The query/key normalization (QK-norm), sized whatever feature count it
    /// names: to `head_dim`, or under [`QkNormPlacement::Projection`] to its
    /// projection's width (`n_heads * head_dim`, `n_kv_heads * head_dim`);
    /// `None` normalizes nothing, and builds no norm.
    #[config(default = "Some(BunsenNormalizationConfig::Rms(RmsNormConfig::new(0)))")]
    pub norm: Option<BunsenNormalizationConfig>,

    /// The width of each head; `None` is `d_model / n_heads`.
    ///
    /// A model whose heads are wider or narrower than that (16 heads of 128
    /// over a 1024-wide model, say) names it here; the query and
    /// output projections then map `d_model` to and from `n_heads * head_dim`.
    #[config(default = "None")]
    pub head_dim: Option<usize>,

    /// Whether the query/key normalization applies to each head, before or
    /// after the rotary embedding, or to the whole projection.
    #[config(default = "QkNormPlacement::AfterRope")]
    pub qk_norm: QkNormPlacement,

    /// Whether the query, key and value projections carry a bias.
    #[config(default = false)]
    pub qkv_bias: bool,

    /// Whether the key projection carries a bias; `None` follows `qkv_bias`.
    ///
    /// A stack that biases its queries and values but not its keys sets
    /// `Some(false)` under a `qkv_bias`.
    #[config(default = "None")]
    pub key_bias: Option<bool>,

    /// Whether the output projection carries a bias.
    #[config(default = false)]
    pub output_bias: bool,

    /// The sliding attention window, in positions: a query attends to itself
    /// and to the `sliding_window - 1` positions before it, never further
    /// back; under a [`Bidirectional`](AttentionMask::Bidirectional) mask,
    /// also to the `sliding_window - 1` positions after it (`|i - j| <
    /// sliding_window`). `None` attends to every key the mask shows.
    ///
    /// A two-sided window of `±r` positions is `r + 1` here: a window of 128
    /// (±64) is 65.
    #[config(default = "None")]
    pub sliding_window: Option<usize>,

    /// Which keys a query sees: the ones up to its own position (a
    /// decoder's), or all of them (an encoder's).
    #[config(default = "AttentionMask::Causal")]
    pub mask: AttentionMask,

    /// The widening the attention's softmax runs in
    /// ([`ScaledDotProductAttentionOptions::softmax_widening`]);
    /// [`Widening::NONE`] runs it in the queries' dtype.
    #[config(default = "Widening::NONE")]
    pub softmax_widening: Widening,

    /// The scores' scale; `None`, `1 / sqrt(head_dim)`. A scale need not be
    /// the head width's; a gain `g` on both the queries and keys is
    /// `g² / sqrt(d)`.
    #[config(default = "None")]
    pub score_scale: Option<f64>,

    /// A soft-cap on the scaled scores before the mask, `c · tanh(s / c)`;
    /// `None`, none.
    #[config(default = "None")]
    pub attn_softcap: Option<f64>,

    /// A value residual: an embedding of the input tokens, gated per KV head
    /// from the attention input, added to the values
    /// ([`forward_with`](CausalSelfAttention::forward_with)).
    /// `None` adds nothing, and builds no gate.
    #[config(default = "None")]
    pub value_residual: Option<ValueResidualConfig>,

    /// A sigmoid gate on the attention's output, before the output
    /// projection ([`AttentionOutputGate`]); `None` gates nothing.
    #[config(default = "None")]
    pub output_gate: Option<AttentionOutputGate>,

    /// A norm on the attention's output, after the gate and before the output
    /// projection, sized to `n_heads * head_dim` whatever feature count it
    /// names; `None` builds none.
    #[config(default = "None")]
    pub output_norm: Option<BunsenNormalizationConfig>,

    /// A learned gain per query head, `[H]`, on the queries after the
    /// QK-norm, applied as its absolute value: `q_h · |g_h|`. It scales head
    /// `h`'s scores by `|g_h|`, so a norm that pins
    /// the queries' scale still leaves each head its own temperature; it
    /// commutes with the rotary embedding. Initialized to ones. `false`
    /// builds none.
    #[config(default = false)]
    pub query_gain: bool,

    /// A per-head relative position bias over a fixed grid of tokens, added to
    /// the scores ([`GridPositionBias`]); the attention then runs over exactly
    /// the grid's tokens, without a KV cache. `None` adds none.
    #[config(default = "None")]
    pub position_bias: Option<GridPositionBiasConfig>,

    /// Talking-heads attention: the heads' scaled scores mixed across heads
    /// before the softmax, and its weights after it ([`TalkingHeads`]). It
    /// takes a bidirectional mask without a window, the same heads for the
    /// keys and values as for the queries, and no soft-cap or position bias.
    /// `false` mixes none.
    #[config(default = false)]
    pub talking_heads: bool,
}

/// Config of a [`CausalSelfAttention`]'s value residual:
///
/// ```text
/// v += gate_scale * sigmoid(gate(x[.., :gate_channels])) * ve
/// ```
///
/// The gate is one scalar per KV head, read from the attention input's first
/// `gate_channels` channels; `ve` is a `[B, T, n_kv_heads * head_dim]` value
/// embedding the caller supplies.
///
/// ## Discussion
///
/// This is `ResFormer`'s value residual, in nanochat's 2026 form.
#[derive(Config, Debug)]
pub struct ValueResidualConfig {
    /// How many of the attention input's leading channels the gate reads.
    #[config(default = 12)]
    pub gate_channels: usize,

    /// The gate's range: `(0, gate_scale)`.
    #[config(default = 3.0)]
    pub gate_scale: f64,
}

/// A sigmoid gate on a [`CausalSelfAttention`]'s output, read from the
/// attention's input and applied before the output projection:
/// `c_proj(y · σ(gate))`.
#[derive(Config, Debug, Copy, PartialEq, Eq)]
pub enum AttentionOutputGate {
    /// One gate per output channel, `[B, T, H d]`, projected by the query
    /// projection: `c_q` is `[D, 2 H d]`,
    /// each head's `d` queries followed by its `d` gates.
    Elementwise,

    /// One gate per head, `[B, T, H]`, from a projection of its own, `c_gate`
    /// `[D, H]` without a bias, scaling each head's whole output.
    Headwise,

    /// One gate per output channel, `[B, T, H d]`, from a projection of its
    /// own, `c_gate` `[D, H d]` without a bias: an
    /// [`Elementwise`](Self::Elementwise) gate stored apart from the queries.
    ElementwiseProjected,
}

/// Where [`CausalSelfAttention`] normalizes its queries and keys: each head,
/// relative to the rotary embedding, or the whole projection.
#[derive(Config, Debug, Copy, PartialEq, Eq)]
pub enum QkNormPlacement {
    /// Rotate, then normalize each head.
    AfterRope,

    /// Normalize each head, then rotate.
    BeforeRope,

    /// Normalize the whole projection, every head together over its full
    /// width (`H * D`), then split it into heads and rotate them.
    Projection,
}

impl QkNormPlacement {
    /// The features a QK-norm of this placement normalizes over, for a
    /// projection of `heads` heads of `head_dim`: `head_dim`, or under
    /// [`Projection`](Self::Projection) `heads * head_dim`.
    pub fn norm_width(
        self,
        heads: usize,
        head_dim: usize,
    ) -> usize {
        match self {
            Self::AfterRope | Self::BeforeRope => head_dim,
            Self::Projection => heads * head_dim,
        }
    }

    /// Normalizes and rotates `x`, a `[B, T, H, D]` query or key, in this
    /// order; with no norm, only rotates it.
    pub fn apply(
        self,
        x: Tensor<4>,
        norm: Option<&BunsenNormalization>,
        r_emb: &RotaryEmbedding,
    ) -> Tensor<4> {
        let Some(norm) = norm else {
            return r_emb.apply(x);
        };
        match self {
            Self::AfterRope => norm.forward(r_emb.apply(x)),
            Self::BeforeRope => r_emb.apply(norm.forward(x)),
            Self::Projection => {
                let [b, t, h, d] = x.dims();
                r_emb.apply(norm.forward(x.reshape([b, t, h * d])).reshape([b, t, h, d]))
            }
        }
    }
}

impl CausalSelfAttentionMeta for CausalSelfAttentionConfig {
    fn d_model(&self) -> usize {
        self.d_model
    }

    fn n_heads(&self) -> usize {
        self.n_heads
    }

    fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    fn head_dim(&self) -> usize {
        self.head_dim.unwrap_or(self.d_model / self.n_heads.max(1))
    }
}

impl CausalSelfAttentionConfig {
    /// Whether the key projection carries a bias: `key_bias`, else
    /// `qkv_bias`.
    pub fn key_bias(&self) -> bool {
        self.key_bias.unwrap_or(self.qkv_bias)
    }

    /// Checks the config: heads that split the width, key/value heads that
    /// divide the query heads, a positive window, and a value-residual gate
    /// within the width.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause naming the field.
    pub fn try_validate(&self) -> BunsenResult<()> {
        const OWNER: &str = "CausalSelfAttentionConfig";
        if self.n_heads == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "n_heads").into());
        }
        if self.n_kv_heads == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "n_kv_heads").into());
        }
        if self.head_dim.is_none() {
            for (field, heads) in [("n_heads", self.n_heads), ("n_kv_heads", self.n_kv_heads)] {
                if !self.d_model.is_multiple_of(heads) {
                    return Err(ConstraintError::new(
                        OWNER,
                        "d_model",
                        Rule::NotMultiple {
                            value: self.d_model,
                            of: format!("{field} ({heads})"),
                        },
                    )
                    .into());
                }
            }
        }
        if self.head_dim() == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "head_dim").into());
        }
        if self.n_kv_heads > self.n_heads {
            return Err(ConstraintError::new(
                OWNER,
                "n_kv_heads",
                Rule::Relation {
                    lhs: ("n_kv_heads".into(), format!("{}", self.n_kv_heads)),
                    op: "<=",
                    rhs: ("n_heads".into(), format!("{}", self.n_heads)),
                },
            )
            .into());
        }
        if !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return Err(ConstraintError::new(
                OWNER,
                "n_heads",
                Rule::NotMultiple {
                    value: self.n_heads,
                    of: format!("n_kv_heads ({})", self.n_kv_heads),
                },
            )
            .into());
        }
        if self.sliding_window == Some(0) {
            return Err(ConstraintError::zero_or_empty(OWNER, "sliding_window").into());
        }
        if let AttentionMask::Blocks { window } = self.mask {
            if window == 0 {
                return Err(ConstraintError::zero_or_empty(OWNER, "mask.window").into());
            }
            if let Some(sliding) = self.sliding_window {
                return Err(ConstraintError::custom(
                    OWNER,
                    "sliding_window",
                    format!("a block mask takes no sliding_window; got {sliding}"),
                )
                .into());
            }
        }
        if self.talking_heads {
            let conflict = [
                (self.mask != AttentionMask::Bidirectional, "mask"),
                (self.sliding_window.is_some(), "sliding_window"),
                (self.n_kv_heads != self.n_heads, "n_kv_heads"),
                (self.attn_softcap.is_some(), "attn_softcap"),
                (self.position_bias.is_some(), "position_bias"),
            ]
            .into_iter()
            .find_map(|(conflict, field)| conflict.then_some(field));
            if let Some(field) = conflict {
                return Err(ConstraintError::custom(
                    OWNER,
                    field,
                    "talking heads take a bidirectional mask without a window, as many key and \
                     value heads as query heads, and no soft-cap or position bias",
                )
                .into());
            }
        }
        if let Some(vr) = &self.value_residual
            && !(1..=self.d_model).contains(&vr.gate_channels)
        {
            return Err(ConstraintError::out_of_range(
                OWNER,
                "value_residual.gate_channels",
                vr.gate_channels,
                format!("1..={}", self.d_model),
            )
            .into());
        }
        Ok(())
    }

    /// [`try_validate`](Self::try_validate), for a config known to be sound.
    ///
    /// # Panics
    ///
    /// When it is not.
    pub fn validate(&self) {
        self.try_validate().ok_or_panic();
    }
}

impl CausalSelfAttentionConfig {
    /// Initializes the module.
    pub fn try_init(
        &self,
        layer_index: usize,
        device: &Device,
    ) -> BunsenResult<CausalSelfAttention> {
        self.try_validate()?;
        let head_dim = self.head_dim();
        let norm = |heads| {
            self.norm
                .clone()
                .map(|n| {
                    n.with_num_features(self.qk_norm.norm_width(heads, head_dim))
                        .try_init(device)
                })
                .transpose()
        };
        let linear =
            |d_in, d_out, bias| LinearConfig::new(d_in, d_out).with_bias(bias).init(device);

        Ok(CausalSelfAttention {
            layer_index,
            head_dim,
            qk_norm: self.qk_norm,
            sliding_window: self.sliding_window,
            mask: self.mask,
            softmax_widening: self.softmax_widening,
            output_gate: self.output_gate,
            c_q: linear(
                self.d_model,
                self.n_heads
                    * head_dim
                    * match self.output_gate {
                        Some(AttentionOutputGate::Elementwise) => 2,
                        _ => 1,
                    },
                self.qkv_bias,
            ),
            c_gate: match self.output_gate {
                Some(AttentionOutputGate::Headwise) => {
                    Some(linear(self.d_model, self.n_heads, false))
                }
                Some(AttentionOutputGate::ElementwiseProjected) => {
                    Some(linear(self.d_model, self.n_heads * head_dim, false))
                }
                _ => None,
            },
            q_norm: norm(self.n_heads)?,
            c_k: linear(self.d_model, self.n_kv_heads * head_dim, self.key_bias()),
            k_norm: norm(self.n_kv_heads)?,
            c_v: linear(self.d_model, self.n_kv_heads * head_dim, self.qkv_bias),
            output_norm: self
                .output_norm
                .clone()
                .map(|n| {
                    n.with_num_features(self.n_heads * head_dim)
                        .try_init(device)
                })
                .transpose()?,
            c_proj: linear(self.n_heads * head_dim, self.d_model, self.output_bias),
            score_scale: self.score_scale,
            attn_softcap: self.attn_softcap,
            value_gate: self.value_residual.as_ref().map(|vr| {
                // As upstream's init: a small positive gate, near half open.
                LinearConfig::new(vr.gate_channels, self.n_kv_heads)
                    .with_bias(false)
                    .with_initializer(Initializer::Uniform {
                        min: 0.0,
                        max: 0.02,
                    })
                    .init(device)
            }),
            value_gate_scale: self.value_residual.as_ref().map(|vr| vr.gate_scale),
            query_gain: self
                .query_gain
                .then(|| Param::from_tensor(Tensor::ones([self.n_heads], device))),
            position_bias: self
                .position_bias
                .as_ref()
                .map(|p| p.try_init(self.n_heads, device))
                .transpose()?,
            talking_heads: self
                .talking_heads
                .then(|| TalkingHeads::init(self.n_heads, device)),
        })
    }

    /// Initializes the module, or panic.
    pub fn init(
        &self,
        layer_index: usize,
        device: &Device,
    ) -> CausalSelfAttention {
        self.try_init(layer_index, device).ok_or_panic()
    }
}

/// Causal Self-Attention Module
///
/// Multi-head causal self-attention with rotary positional embeddings,
/// optional Group Query Attention (fewer KV heads than query heads), optional
/// per-head query/key normalization, optional projection biases, an
/// optional sliding window, an optional score scale and soft-cap, an
/// optional gated value residual, and an optional output gate. Construct via
/// [`CausalSelfAttentionConfig`] and `.init(layer_index, device)`, then call
/// [`forward`](CausalSelfAttention::forward) with an input sequence, a
/// [`RotaryEmbedding`], and an optional [`KVCache`].
///
/// Built by [`CausalSelfAttentionConfig`].
#[derive(Module, Debug)]
pub struct CausalSelfAttention {
    /// Layer Index.
    pub layer_index: usize,

    /// Head Dimension.
    pub head_dim: usize,

    /// Where the query/key normalization applies.
    #[module(skip)]
    pub qk_norm: QkNormPlacement,

    /// The sliding attention window, in positions, if any: one-sided under a
    /// causal mask, two-sided under a bidirectional one
    /// ([`CausalSelfAttentionConfig::sliding_window`]).
    #[module(skip)]
    pub sliding_window: Option<usize>,

    /// Which keys a query sees.
    #[module(skip)]
    pub mask: AttentionMask,

    /// The widening the softmax runs in.
    #[module(skip)]
    pub softmax_widening: Widening,

    /// The sigmoid gate on the output, if any
    /// ([`CausalSelfAttentionConfig::output_gate`]).
    #[module(skip)]
    pub output_gate: Option<AttentionOutputGate>,

    /// Query Linear: `[D, H d]`, or `[D, 2 H d]` under an
    /// [`Elementwise`](AttentionOutputGate::Elementwise) gate (each head's
    /// queries, then its gates).
    pub c_q: Linear,

    /// A [`Headwise`](AttentionOutputGate::Headwise) gate's projection,
    /// `[D, H]`, or an
    /// [`ElementwiseProjected`](AttentionOutputGate::ElementwiseProjected)
    /// one's, `[D, H d]`; `None` without one.
    pub c_gate: Option<Linear>,

    /// Query Normalization; `None` without QK-norm.
    pub q_norm: Option<BunsenNormalization>,

    /// Key Linear.
    pub c_k: Linear,

    /// Key Normalization; `None` without QK-norm.
    pub k_norm: Option<BunsenNormalization>,

    /// Value Linear.
    pub c_v: Linear,

    /// The norm before the output projection, if any
    /// ([`CausalSelfAttentionConfig::output_norm`]).
    pub output_norm: Option<BunsenNormalization>,

    /// Output Projection Linear.
    pub c_proj: Linear,

    /// The scores' scale; `None`, `1 / sqrt(head_dim)`.
    #[module(skip)]
    pub score_scale: Option<f64>,

    /// The soft-cap on the scaled scores, if any.
    #[module(skip)]
    pub attn_softcap: Option<f64>,

    /// The value residual's gate: the attention input's first channels to
    /// one scalar per KV head. `None` without a value residual.
    pub value_gate: Option<Linear>,

    /// The value residual's gate range, `(0, value_gate_scale)`.
    #[module(skip)]
    pub value_gate_scale: Option<f64>,

    /// The per-head query gain `[H]`, applied as `|g|` after the QK-norm
    /// ([`CausalSelfAttentionConfig::query_gain`]); `None` without one.
    pub query_gain: Option<Param<Tensor<1>>>,

    /// The per-head relative position bias over a grid of tokens
    /// ([`CausalSelfAttentionConfig::position_bias`]); `None` without one.
    pub position_bias: Option<GridPositionBias>,

    /// The head mixes of talking-heads attention
    /// ([`CausalSelfAttentionConfig::talking_heads`]); `None` without them.
    pub talking_heads: Option<TalkingHeads>,
}

impl CausalSelfAttentionMeta for CausalSelfAttention {
    fn d_model(&self) -> usize {
        self.c_q.weight.dims()[0]
    }

    fn n_heads(&self) -> usize {
        self.c_proj.weight.dims()[0] / self.head_dim()
    }

    fn n_kv_heads(&self) -> usize {
        self.c_k.weight.dims()[1] / self.head_dim()
    }

    fn head_dim(&self) -> usize {
        self.head_dim
    }
}

impl crate::burner::module::InputDTypes for CausalSelfAttention {
    /// Its projections' dtype.
    fn preferred_dtype(&self) -> FloatDType {
        FloatDType::from(self.c_q.weight.val().dtype())
    }
}

impl crate::burner::module::ResultDType for CausalSelfAttention {
    /// Its own: the output projection's.
    fn result_dtype(
        &self,
        _input: FloatDType,
    ) -> FloatDType {
        crate::burner::module::InputDTypes::preferred_dtype(self)
    }
}

impl CausalSelfAttention {
    /// The queries and keys of `input`: projected, normalized and rotated;
    /// and the output gate's logits, under an output gate.
    ///
    /// # Arguments
    /// - `input`: a `[B, T, D]` sequence.
    /// - `r_emb`: a rotary embedding with len ``T``.
    ///
    /// # Returns
    /// - `[B, H_q, T, head_dim]` queries, `[B, H_kv, T, head_dim]` keys, and
    ///   the gate logits: `[B, T, H_q * head_dim]` under an
    ///   [`Elementwise`](AttentionOutputGate::Elementwise) or
    ///   [`ElementwiseProjected`](AttentionOutputGate::ElementwiseProjected)
    ///   gate, `[B, T, H_q]` under a
    ///   [`Headwise`](AttentionOutputGate::Headwise) one, `None` without a
    ///   gate.
    fn queries_keys(
        &self,
        input: Tensor<3>,
        r_emb: &RotaryEmbedding,
    ) -> (Tensor<4>, Tensor<4>, Option<Tensor<3>>) {
        let [b, t] = unpack_shape_contract!(["B", "T", "D"], &input.dims(), &["B", "T"]);
        let (h, d) = (self.n_heads(), self.head_dim());
        let q = self.c_q.forward(input.clone());
        let (q, gate) = match self.output_gate {
            Some(AttentionOutputGate::Elementwise) => {
                let q = q.reshape([b, t, h, 2 * d]);
                let gate = q.clone().slice(s![.., .., .., d..]).reshape([b, t, h * d]);
                (q.slice(s![.., .., .., ..d]), Some(gate))
            }
            Some(AttentionOutputGate::Headwise | AttentionOutputGate::ElementwiseProjected) => {
                let c_gate = self.c_gate.as_ref().expect("a projected gate has c_gate");
                (q.reshape([b, t, h, d]), Some(c_gate.forward(input.clone())))
            }
            None => (q.reshape([b, t, h, d]), None),
        };
        let q = self.qk_norm.apply(q, self.q_norm.as_ref(), r_emb);
        let q = match &self.query_gain {
            Some(gain) => q * gain.val().abs().reshape([1, 1, h, 1]),
            None => q,
        }
        .swap_dims(1, 2);
        let k = self
            .c_k
            .forward(input)
            .reshape([b, t, self.n_kv_heads(), self.head_dim()]);
        let k = self
            .qk_norm
            .apply(k, self.k_norm.as_ref(), r_emb)
            .swap_dims(1, 2);
        (q, k, gate)
    }

    /// The scores' scale: [`score_scale`](CausalSelfAttentionConfig::score_scale),
    /// else `1 / sqrt(head_dim)`.
    fn scale(&self) -> f64 {
        self.score_scale
            .unwrap_or_else(|| 1.0 / (self.head_dim() as f64).sqrt())
    }

    /// The attention's own sdpa options: the head grouping, the softmax's
    /// widening, the scores' scale and soft-cap.
    fn sdpa_config(&self) -> ScaledDotProductAttentionOptions {
        ScaledDotProductAttentionOptions::new()
            .with_enable_gqa(self.gqa_enabled())
            .with_softmax_widening(self.softmax_widening)
            .with_scale(self.score_scale)
            .with_softcap(self.attn_softcap)
    }

    /// The values of `input`, `[B, H_kv, T, head_dim]`, with the value
    /// residual added when there is one.
    ///
    /// # Panics
    /// If `value_embed` is given to an attention without a value residual,
    /// or withheld from one with a value residual.
    fn values(
        &self,
        input: Tensor<3>,
        value_embed: Option<Tensor<3>>,
    ) -> Tensor<4> {
        let [b, t] = unpack_shape_contract!(["B", "T", "D"], &input.dims(), &["B", "T"]);
        let shape = [b, t, self.n_kv_heads(), self.head_dim()];
        let v = self.c_v.forward(input.clone()).reshape(shape);
        let v = match (&self.value_gate, value_embed) {
            (None, None) => v,
            (Some(gate), Some(ve)) => {
                #[cfg(any(debug_assertions, test))]
                crate::contracts::assert_shape_contract_periodically!(
                    ["B", "T", "V"],
                    &ve.dims(),
                    &[
                        ("B", b),
                        ("T", t),
                        ("V", self.n_kv_heads() * self.head_dim())
                    ]
                );
                let channels = gate.weight.dims()[0];
                let scale = self.value_gate_scale.unwrap_or(1.0);
                // [B, T, H_kv, 1]: one gate per KV head.
                let g = burn::tensor::activation::sigmoid(gate.forward(input.slice(s![
                    ..,
                    ..,
                    ..channels
                ])))
                .mul_scalar(scale)
                .unsqueeze_dim::<4>(3);
                v + g * ve.reshape(shape)
            }
            (None, Some(_)) => {
                panic!("a value embedding for an attention without a value residual")
            }
            (Some(_), None) => {
                panic!("an attention with a value residual needs its value embedding")
            }
        };
        v.swap_dims(1, 2)
    }

    /// The keys each query of an uncached `t`-position input sees, `[t, t]`
    /// (true attends), as the mask and the sliding window give them; `None`
    /// when that is every key, or every key up to the query's own position
    /// under a [`Causal`](AttentionMask::Causal) mask (the fast causal path).
    fn uncached_visible(
        &self,
        t: usize,
        device: &Device,
    ) -> Option<Tensor<2, Bool>> {
        let window = self.sliding_window.filter(|&w| w < t);
        let visible = match self.mask {
            AttentionMask::Causal => window.map(|w| causal_window_visible(t, t, Some(w), device)),
            AttentionMask::Bidirectional => window.map(|w| two_sided_window_visible(t, w, device)),
            AttentionMask::Blocks { window } => {
                (window < t).then(|| window_block_mask(t, window, device).bool_not())
            }
        };
        #[cfg(any(debug_assertions, test))]
        if let Some(visible) = &visible {
            crate::contracts::assert_shape_contract_periodically!(
                ["queries", "keys"],
                &visible.dims(),
                &[("queries", t), ("keys", t)]
            );
        }
        visible
    }

    /// The position bias of `t_q` queries over `t_kv` keys, `[heads, t_q,
    /// t_kv]`, in `dtype`; `None` without one.
    ///
    /// # Panics
    ///
    /// When the queries or the keys are not the bias's grid's tokens.
    fn grid_bias(
        &self,
        t_q: usize,
        t_kv: usize,
        dtype: FloatDType,
    ) -> Option<Tensor<3>> {
        let bias = self.position_bias.as_ref()?;
        let n = bias.n_tokens();
        assert!(
            t_q == n && t_kv == n,
            "a position bias over {n} tokens attends {t_q} queries over {t_kv} keys"
        );
        Some(bias.pair_bias(dtype))
    }

    /// The attention weights an uncached [`forward`](Self::forward) of
    /// `input` applies: per query head, `softmax(q k^T / sqrt(head_dim))`
    /// over the keys at and before each query, within the sliding window when
    /// there is one.
    ///
    /// # Arguments
    /// - `input`: a `[B, T, D]` sequence.
    /// - `r_emb`: a rotary embedding with len ``T``.
    ///
    /// # Returns
    /// - `[B, H_q, T, T]`, each row a distribution over the keys; zero at the
    ///   keys the mask and the window hide (above the diagonal, under a causal
    ///   mask).
    pub fn attention_weights(
        &self,
        input: Tensor<3>,
        r_emb: &RotaryEmbedding,
    ) -> Tensor<4> {
        let [b, t] = unpack_shape_contract!(
            ["B", "T", "D"],
            &input.dims(),
            &["B", "T"],
            &[("D", self.d_model())]
        );
        #[cfg(not(any(debug_assertions, test)))]
        let _ = b;
        let (q, k, _) = self.queries_keys(input, r_emb);
        let visible = self.uncached_visible(t, &q.device());
        let bias = self.grid_bias(t, t, FloatDType::from(q.dtype()));
        let weights = match &self.talking_heads {
            Some(heads) => heads.weights(q, k, self.scale()),
            None => sdpa_attn_weight(
                q,
                k,
                bias,
                visible.clone(),
                None,
                self.sdpa_config()
                    .with_is_causal(visible.is_none() && self.mask == AttentionMask::Causal),
            ),
        };
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["B", "H", "T", "T"],
            &weights.dims(),
            &[("B", b), ("H", self.n_heads()), ("T", t)]
        );
        weights
    }

    /// Forward Pass.
    ///
    /// # Arguments
    /// - `input`: a `[B, T, D]` sequence.
    /// - `r_emb`: a rotary embedding with len ``T``.
    /// - `kv_cache`: optional KV cache.
    ///
    /// # Returns
    /// - `[B, T, D]` attention.
    ///
    /// # Panics
    /// If the attention has a value residual: that needs
    /// [`forward_with`](Self::forward_with).
    pub fn forward(
        &self,
        input: Tensor<3>,
        r_emb: &RotaryEmbedding,
        kv_cache: &mut Option<&mut KVCache>,
    ) -> Tensor<3> {
        self.forward_with(input, r_emb, kv_cache, AttentionSides::default())
    }

    /// Forward Pass, with the side inputs a configured attention takes.
    ///
    /// # Arguments
    /// - `input`: a `[B, T, D]` sequence.
    /// - `r_emb`: a rotary embedding with len ``T``.
    /// - `kv_cache`: optional KV cache.
    /// - `sides`: the value embedding of an attention with a value residual,
    ///   and the keys that are not padding.
    ///
    /// # Returns
    /// - `[B, T, D]` attention.
    ///
    /// # Panics
    /// If a value embedding is given to an attention without a value
    /// residual, or withheld from one with a value residual; or a KV cache
    /// is given to a bidirectional attention.
    pub fn forward_with(
        &self,
        input: Tensor<3>,
        r_emb: &RotaryEmbedding,
        kv_cache: &mut Option<&mut KVCache>,
        sides: AttentionSides,
    ) -> Tensor<3> {
        let AttentionSides {
            value_embed,
            key_valid,
            visible,
        } = sides;
        assert!(
            visible.is_none() || kv_cache.is_none(),
            "a per-item attention mask is an encoder's: it takes no KV cache"
        );
        let [b, t_q] = unpack_shape_contract!(
            ["B", "T", "D"],
            &input.dims(),
            &["B", "T"],
            &[("D", self.d_model())]
        );

        #[cfg(any(debug_assertions, test))]
        crate::burner::module::assert_input_dtype(self, input.dtype(), "causal self-attention");

        let (q, k, gate) = self.queries_keys(input.clone(), r_emb);

        let v = self.values(input, value_embed);

        // B, H_?, T, D

        let mut k = k;
        let mut v = v;

        if let Some(kvc) = kv_cache {
            (k, v) = (*kvc).insert_kv(self.layer_index, k.clone(), v.clone());
        }
        let mut t_kv = k.dims()[2];

        // The window binds only once there are more keys than it spans. One
        // new token sees the window's last keys, which a slice keeps; anything
        // else is masked.
        let window = self.sliding_window.filter(|&w| w < t_kv);
        if let (Some(w), 1) = (window, t_q) {
            k = k.slice(s![.., .., t_kv - w..]);
            v = v.slice(s![.., .., t_kv - w..]);
            t_kv = w;
        }

        let attn_mask: Option<Tensor<2, Bool>>;
        let is_causal: bool;
        if self.mask != AttentionMask::Causal {
            assert!(
                kv_cache.is_none(),
                "an encoder's attention (a bidirectional or block mask) takes no KV cache"
            );
            attn_mask = self.uncached_visible(t_q, &q.device());
            is_causal = false;
        } else if let (Some(w), true) = (window, t_q > 1) {
            attn_mask = Some(causal_window_visible(t_q, t_kv, Some(w), &q.device()));
            is_causal = false;
        } else if kv_cache.is_none() || t_q == t_kv {
            attn_mask = None;
            is_causal = true;
        } else if t_q == 1 {
            attn_mask = None;
            is_causal = false;
        } else {
            let device = q.device();
            let mut mask = Tensor::<2, Bool>::empty([t_q, t_kv], &device);
            let prefix_len = t_kv - t_q;
            if prefix_len > 0 {
                mask = mask.slice_fill(s![.., ..prefix_len], true);
            }
            // Causal within the chunk: each new token sees itself and the
            // new tokens before it.
            let fill = Tensor::<2, Int>::ones([t_q, t_q], &device).tril(0).bool();
            mask = mask.slice_assign(s![.., prefix_len..], fill);

            attn_mask = Some(mask);
            is_causal = false;
        };

        let cfg = self.sdpa_config().with_is_causal(is_causal);
        let bias = self.grid_bias(t_q, t_kv, FloatDType::from(q.dtype()));

        let y = match &self.talking_heads {
            Some(heads) => {
                assert!(
                    key_valid.is_none() && visible.is_none(),
                    "talking heads attend every key: no padding mask"
                );
                heads.attend(q, k, v, self.scale())
            }
            None => scaled_dot_product_attention(
                q,
                k,
                v,
                bias,
                attn_mask,
                match (key_valid, visible) {
                    (None, visible) => visible,
                    (Some(valid), None) => Some(valid.unsqueeze_dim(1)),
                    (Some(valid), Some(visible)) => {
                        let shape = visible.shape();
                        Some(visible.bool_and(valid.unsqueeze_dim::<3>(1).expand(shape)))
                    }
                },
                cfg,
            ),
        }
        .swap_dims(1, 2)
        .reshape([
            b as i32,
            t_q as i32,
            (self.n_heads() * self.head_dim()) as i32,
        ]);
        let y = match (self.output_gate, gate) {
            (
                Some(AttentionOutputGate::Elementwise | AttentionOutputGate::ElementwiseProjected),
                Some(gate),
            ) => y * burn::tensor::activation::sigmoid(gate),
            (Some(AttentionOutputGate::Headwise), Some(gate)) => {
                let (h, d) = (self.n_heads(), self.head_dim());
                (y.reshape([b, t_q, h, d])
                    * burn::tensor::activation::sigmoid(gate).unsqueeze_dim::<4>(3))
                .reshape([b, t_q, h * d])
            }
            _ => y,
        };
        let y = match &self.output_norm {
            Some(norm) => norm.forward(y),
            None => y,
        };

        let y = self.c_proj.forward(y);

        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["B", "T", "D"],
            &y.dims(),
            &[("B", b), ("T", t_q), ("D", self.d_model())]
        );

        y
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{
        Distribution,
        Tolerance,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::transformers::embedding::{
            RotaryEmbedding,
            RotaryEmbeddingConfig,
        },
        burner::module::ModuleInit,
        contracts::assert_shape_contract,
        errors::testing::{
            ErrorMatcher,
            predicate,
        },
        ops::transformers::attention::KVCacheConfig,
        support::testing::{
            REORDER,
            ROUNDING,
            assert_meta,
            assert_tensors_close,
            cpu_device,
            guarded_performance_device,
            seeded_tensor,
        },
    };

    /// The config's fields and its meta agree, and the head width is `d_model /
    /// n_heads`.
    #[test]
    fn test_csa_config() {
        let cfg = CausalSelfAttentionConfig::new(3, 2, 4);
        assert_eq!(cfg.d_model, 4);
        assert_eq!(cfg.n_heads, 3);
        assert_eq!(cfg.n_kv_heads, 2);
        assert_eq!(cfg.d_model(), 4);
        assert_eq!(cfg.n_heads(), 3);
        assert_eq!(cfg.n_kv_heads(), 2);
        assert_eq!(cfg.head_dim(), 1);
    }

    /// A grouped-query attention's forward keeps the `[B, T, D]` shape of its
    /// input.
    #[test]
    #[serial]
    fn test_csa_forward() {
        let device = cpu_device();

        let batch = 1;
        let seq_len = 10;

        let d_model = 1024;
        let n_heads = 128;
        let n_kv_heads = 64;
        let layer_index = 12;

        let cfg = CausalSelfAttentionConfig::new(n_heads, n_kv_heads, d_model);
        let csa: CausalSelfAttention = cfg.init(layer_index, &device);

        let re_cfg = RotaryEmbeddingConfig::new(seq_len, csa.head_dim());
        let r_emb: RotaryEmbedding = re_cfg.init(&device);

        let input: Tensor<3> = seeded_tensor(
            101,
            [batch, seq_len, d_model],
            Distribution::Default,
            &device,
        );

        let mut kv_cache: Option<&mut KVCache> = None;

        let output = csa.forward(input.clone(), &r_emb, &mut kv_cache);
        assert_shape_contract!(
            ["B", "T", "D"],
            &output.dims(),
            &[("B", batch), ("T", seq_len), ("D", d_model)]
        );
    }

    /// The weights are what the forward pass applies: each row a causal
    /// distribution, and the values they weigh, projected, the output.
    #[test]
    #[serial]
    fn test_attention_weights_are_the_forwards() {
        let device = cpu_device();
        let (batch, seq_len, d_model, n_heads, n_kv_heads) = (2, 6, 32, 4, 2);
        let csa: CausalSelfAttention =
            CausalSelfAttentionConfig::new(n_heads, n_kv_heads, d_model).init(0, &device);
        let head_dim = csa.head_dim();
        let r_emb: RotaryEmbedding = RotaryEmbeddingConfig::new(seq_len, head_dim).init(&device);
        let input: Tensor<3> = seeded_tensor(
            102,
            [batch, seq_len, d_model],
            Distribution::Default,
            &device,
        );

        let weights = csa.attention_weights(input.clone(), &r_emb);
        assert_eq!(weights.dims(), [batch, n_heads, seq_len, seq_len]);
        let sums = weights.clone().sum_dim(3);
        assert_tensors_close(&sums, &Tensor::ones_like(&sums), REORDER);
        let upper = weights.clone().triu(1).abs().max().into_scalar::<f32>();
        assert_eq!(upper, 0.0);

        let v = csa
            .c_v
            .forward(input.clone())
            .reshape([batch, seq_len, n_kv_heads, head_dim])
            .swap_dims(1, 2);
        let v = crate::ops::repeat::repeat_interleave::<4, 5, _>(v, n_heads / n_kv_heads, 1);
        let applied = csa
            .c_proj
            .forward(weights.matmul(v).swap_dims(1, 2).reshape([
                batch,
                seq_len,
                n_heads * head_dim,
            ]));
        let forward = csa.forward(input, &r_emb, &mut None);
        assert_tensors_close(&applied, &forward, ROUNDING);
    }

    /// A bidirectional attention sees every key, the ones after a query
    /// too, but an item's padding: the forward is the softmax over an
    /// item's valid keys, so a valid query's output does not depend on what
    /// the padding holds.
    #[test]
    #[serial]
    fn test_bidirectional_with_padding() {
        let device = cpu_device();
        let (seq_len, d_model, n_heads) = (5, 16, 2);
        let csa: CausalSelfAttention = CausalSelfAttentionConfig::new(n_heads, n_heads, d_model)
            .with_norm(None)
            .with_mask(AttentionMask::Bidirectional)
            .init(0, &device);
        let r_emb: RotaryEmbedding =
            RotaryEmbeddingConfig::new(seq_len, csa.head_dim()).init(&device);
        let input = seeded_tensor::<3>(4, [2, seq_len, d_model], Distribution::Default, &device);

        let weights = csa.attention_weights(input.clone(), &r_emb);
        let upper = weights.triu(1).abs().max().into_scalar::<f32>();
        assert!(upper > 0.0, "a query sees the keys after it");

        // Item 1 is 3 long: its last two positions are padding, so changing
        // them changes none of its first three outputs.
        let valid =
            crate::ops::transformers::attention::length_mask(&[seq_len, 3], seq_len, &device);
        let forward = |x: Tensor<3>| {
            csa.forward_with(
                x,
                &r_emb,
                &mut None,
                AttentionSides {
                    key_valid: Some(valid.clone()),
                    ..Default::default()
                },
            )
        };
        let noise = seeded_tensor::<3>(5, [1, 2, d_model], Distribution::Default, &device);
        let changed = input.clone().slice_assign([1..2, 3..5, 0..d_model], noise);
        assert_tensors_close(
            &forward(input.clone()).slice([1..2, 0..3, 0..d_model]),
            &forward(changed.clone()).slice([1..2, 0..3, 0..d_model]),
            Tolerance::default(),
        );
        // Item 0, all valid, does depend on its last positions.
        let changed0 = input.clone().slice_assign(
            [0..1, 3..5, 0..d_model],
            seeded_tensor::<3>(6, [1, 2, d_model], Distribution::Default, &device),
        );
        assert!(!forward(input).slice([0..1, 0..3, 0..d_model]).all_close(
            forward(changed0).slice([0..1, 0..3, 0..d_model]),
            None,
            None
        ));
    }

    /// A per-item `[B, T, T]` mask: a query's output is the softmax over the
    /// keys it sees alone; with the key padding too, the two intersect.
    #[test]
    #[serial]
    fn test_bidirectional_with_a_visibility_mask() {
        let device = cpu_device();
        let (t, d_model, n_heads) = (4, 16, 2);
        let csa: CausalSelfAttention = CausalSelfAttentionConfig::new(n_heads, n_heads, d_model)
            .with_norm(None)
            .with_mask(AttentionMask::Bidirectional)
            .init(0, &device);
        let r_emb: RotaryEmbedding = RotaryEmbeddingConfig::new(t, csa.head_dim()).init(&device);
        let input = seeded_tensor::<3>(4, [1, t, d_model], Distribution::Default, &device);
        // Positions 2 and 3 are padding, hidden from each other alone (Mllama's
        // vision encoder's mask): the real queries see every key.
        let pad = [false, false, true, true];
        let pairs: Vec<bool> = (0..t * t).map(|i| !(pad[i / t] && pad[i % t])).collect();
        let visible = Tensor::<3, Bool>::from_data(
            burn::tensor::TensorData::new(pairs.clone(), [1, t, t]),
            &device,
        );
        let forward = |sides| csa.forward_with(input.clone(), &r_emb, &mut None, sides);
        let got = forward(AttentionSides {
            visible: Some(visible.clone()),
            ..Default::default()
        });
        // By hand: the scores, the hidden pairs at -inf, the softmax, the
        // values.
        let (q, k, _) = csa.queries_keys(input.clone(), &r_emb);
        let v = csa.values(input.clone(), None);
        let hide = visible.clone().bool_not().float().unsqueeze_dim::<4>(1) * -1e9;
        let w =
            burn::tensor::activation::softmax(q.matmul(k.swap_dims(2, 3)) * csa.scale() + hide, 3);
        let want = csa.c_proj.forward(w.matmul(v).swap_dims(1, 2).reshape([
            1,
            t,
            n_heads * csa.head_dim(),
        ]));
        assert_tensors_close(&got, &want, Tolerance::default());
        // The real queries see every key: unmasked, they are the plain pass.
        let plain = forward(AttentionSides::default());
        assert_tensors_close(
            &got.clone().slice_dim(1, 0..2),
            &plain.slice_dim(1, 0..2),
            Tolerance::default(),
        );
        // With the key padding as well (keys 3 on), query 0 sees keys 0..3.
        let valid = crate::ops::transformers::attention::length_mask(&[3], t, &device);
        let both = forward(AttentionSides {
            key_valid: Some(valid.clone()),
            visible: Some(visible),
            ..Default::default()
        });
        let padded = forward(AttentionSides {
            key_valid: Some(valid),
            ..Default::default()
        });
        assert_tensors_close(
            &both.slice_dim(1, 0..2),
            &padded.slice_dim(1, 0..2),
            Tolerance::default(),
        );
    }

    /// A bidirectional attention under a two-sided window: each query's
    /// output is the output an unwindowed pass computes over only the
    /// window centred on it (`|i - j| < w`), the keys after it too; the
    /// weights are zero outside the band.
    #[test]
    #[serial]
    fn test_two_sided_window_is_the_window_alone() {
        let device = cpu_device();
        let (seq_len, window) = (9, 3);
        let csa: CausalSelfAttention = CausalSelfAttentionConfig::new(4, 2, 16)
            .with_norm(None)
            .with_mask(AttentionMask::Bidirectional)
            .with_sliding_window(Some(window))
            .init(0, &device);
        let r_emb = RotaryEmbeddingConfig::new(seq_len, csa.head_dim()).init(&device);
        let input = seeded_tensor::<3>(7, [2, seq_len, 16], Distribution::Default, &device);
        let full = csa.forward(input.clone(), &r_emb, &mut None);

        let mut unwindowed = csa.clone();
        unwindowed.sliding_window = None;
        for i in 0..seq_len {
            let (start, end) = ((i + 1).saturating_sub(window), (i + window).min(seq_len));
            let alone = unwindowed.forward(
                input.clone().slice(s![.., start..end]),
                &r_emb.clip_range(start..end),
                &mut None,
            );
            assert_tensors_close(
                &full.clone().slice(s![.., i..=i]),
                &alone.slice(s![.., i - start..=i - start]),
                Tolerance::default(),
            );
        }

        let weights = csa.attention_weights(input, &r_emb);
        let sums = weights.clone().sum_dim(3);
        assert_tensors_close(&sums, &Tensor::ones_like(&sums), REORDER);
        let outside = weights
            .clone()
            .triu(window as i64)
            .abs()
            .max()
            .into_scalar::<f32>()
            + weights
                .clone()
                .tril(-(window as i64))
                .abs()
                .max()
                .into_scalar::<f32>();
        assert_eq!(outside, 0.0);
        let after = weights.triu(1).abs().max().into_scalar::<f32>();
        assert!(after > 0.0, "a query sees the keys after it");
    }

    /// A block mask is attention within each block alone: each block's
    /// output is the unmasked pass over that block (the last one short), and
    /// the weights are zero across blocks.
    #[test]
    #[serial]
    fn test_block_mask_is_each_block_alone() {
        let device = cpu_device();
        let (seq_len, window) = (7, 3);
        let csa: CausalSelfAttention = CausalSelfAttentionConfig::new(4, 2, 16)
            .with_norm(None)
            .with_mask(AttentionMask::Blocks { window })
            .init(0, &device);
        let r_emb = RotaryEmbeddingConfig::new(seq_len, csa.head_dim()).init(&device);
        let input = seeded_tensor::<3>(5, [2, seq_len, 16], Distribution::Default, &device);
        let full = csa.forward(input.clone(), &r_emb, &mut None);

        let mut unmasked = csa.clone();
        unmasked.mask = AttentionMask::Bidirectional;
        for start in (0..seq_len).step_by(window) {
            let end = (start + window).min(seq_len);
            let alone = unmasked.forward(
                input.clone().slice(s![.., start..end]),
                &r_emb.clip_range(start..end),
                &mut None,
            );
            assert_tensors_close(
                &full.clone().slice(s![.., start..end]),
                &alone,
                Tolerance::default(),
            );
        }

        let weights = csa.attention_weights(input, &r_emb);
        let across: f32 = (0..seq_len)
            .flat_map(|i| (0..seq_len).map(move |j| (i, j)))
            .filter(|(i, j)| i / window != j / window)
            .map(|(i, j)| {
                weights
                    .clone()
                    .slice(s![.., .., i..=i, j..=j])
                    .abs()
                    .max()
                    .into_scalar::<f32>()
            })
            .sum();
        assert_eq!(across, 0.0);
    }

    /// Each refusal is a `Constraint` naming its field: heads that don't split
    /// the width, more key/value heads than query heads, a block mask with a
    /// sliding window or an empty window, a gate wider than the width.
    #[test]
    fn test_try_validate_refusals() {
        let refused = |config: CausalSelfAttentionConfig, field: &'static str| {
            ErrorMatcher::constraint()
                .cause(predicate(field, move |e: &ConstraintError| {
                    e.field == field
                }))
                .assert_err(&config.try_validate());
        };
        refused(CausalSelfAttentionConfig::new(0, 1, 16), "n_heads");
        refused(CausalSelfAttentionConfig::new(3, 3, 16), "d_model");
        refused(CausalSelfAttentionConfig::new(2, 4, 16), "n_kv_heads");
        refused(CausalSelfAttentionConfig::new(4, 3, 24), "n_heads");
        refused(
            CausalSelfAttentionConfig::new(4, 2, 16).with_sliding_window(Some(0)),
            "sliding_window",
        );
        refused(
            CausalSelfAttentionConfig::new(4, 2, 16)
                .with_mask(AttentionMask::Blocks { window: 3 })
                .with_sliding_window(Some(2)),
            "sliding_window",
        );
        refused(
            CausalSelfAttentionConfig::new(4, 2, 16).with_mask(AttentionMask::Blocks { window: 0 }),
            "mask.window",
        );
        CausalSelfAttentionConfig::new(4, 2, 16)
            .try_validate()
            .unwrap();
    }

    /// `validate` is `try_validate`'s panicking twin.
    #[test]
    #[should_panic(expected = "CausalSelfAttentionConfig.mask.window")]
    fn test_validate_panics() {
        CausalSelfAttentionConfig::new(4, 2, 16)
            .with_mask(AttentionMask::Blocks { window: 0 })
            .validate();
    }

    /// The two-sided window and an item's padding mask together: a valid
    /// query's output is the unwindowed pass over the valid keys of its
    /// window, whatever the padding holds.
    #[test]
    #[serial]
    fn test_two_sided_window_with_padding() {
        let device = cpu_device();
        let (seq_len, window, valid_len) = (7, 3, 5);
        let csa: CausalSelfAttention = CausalSelfAttentionConfig::new(2, 2, 16)
            .with_norm(None)
            .with_mask(AttentionMask::Bidirectional)
            .with_sliding_window(Some(window))
            .init(0, &device);
        let r_emb = RotaryEmbeddingConfig::new(seq_len, csa.head_dim()).init(&device);
        let input = seeded_tensor::<3>(3, [1, seq_len, 16], Distribution::Default, &device);
        let valid =
            crate::ops::transformers::attention::length_mask(&[valid_len], seq_len, &device);
        let padded = csa.forward_with(
            input.clone(),
            &r_emb,
            &mut None,
            AttentionSides {
                key_valid: Some(valid),
                ..Default::default()
            },
        );
        let mut unwindowed = csa.clone();
        unwindowed.sliding_window = None;
        for i in 0..valid_len {
            let (start, end) = ((i + 1).saturating_sub(window), (i + window).min(valid_len));
            let alone = unwindowed.forward(
                input.clone().slice(s![.., start..end]),
                &r_emb.clip_range(start..end),
                &mut None,
            );
            assert_tensors_close(
                &padded.clone().slice(s![.., i..=i]),
                &alone.slice(s![.., i - start..=i - start]),
                Tolerance::default(),
            );
        }
    }

    /// A bidirectional attention handed a KV cache panics: it takes none.
    #[test]
    #[serial]
    #[should_panic(expected = "takes no KV cache")]
    fn test_bidirectional_takes_no_cache() {
        let device = cpu_device();
        let csa: CausalSelfAttention = CausalSelfAttentionConfig::new(2, 2, 16)
            .with_mask(AttentionMask::Bidirectional)
            .init(0, &device);
        let r_emb: RotaryEmbedding = RotaryEmbeddingConfig::new(3, csa.head_dim()).init(&device);
        let mut cache = KVCacheConfig::new(1, 2, 3, csa.head_dim(), 1).init(&device);
        let _ = csa.forward(
            Tensor::zeros([1, 3, 16], &device),
            &r_emb,
            &mut Some(&mut cache),
        );
    }

    /// The scores' scale and soft-cap reach the softmax: the weights are
    /// `softmax(c · tanh(q kᵀ · scale / c))` over the visible keys. A default
    /// layer has neither.
    #[test]
    #[serial]
    fn test_score_scale_and_softcap() {
        let device = cpu_device();
        let (batch, seq_len, d_model, n_heads, n_kv_heads) = (1, 5, 16, 2, 1);
        let (scale, cap) = (0.9, 0.7);
        let csa: CausalSelfAttention = CausalSelfAttentionConfig::new(n_heads, n_kv_heads, d_model)
            .with_score_scale(Some(scale))
            .with_attn_softcap(Some(cap))
            .init(0, &device);
        let r_emb: RotaryEmbedding =
            RotaryEmbeddingConfig::new(seq_len, csa.head_dim()).init(&device);
        let input =
            seeded_tensor::<3>(3, [batch, seq_len, d_model], Distribution::Default, &device);

        let (q, k, _) = csa.queries_keys(input.clone(), &r_emb);
        let k = crate::ops::repeat::repeat_interleave::<4, 5, _>(k, n_heads / n_kv_heads, 1);
        let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale);
        assert!(
            scores.clone().abs().max().into_scalar::<f32>() > cap as f32,
            "the cap binds"
        );
        let capped = scores.div_scalar(cap).tanh().mul_scalar(cap);
        let visible = Tensor::<2, Int>::ones([seq_len, seq_len], &device)
            .tril(0)
            .bool();
        let expected = burn::tensor::activation::softmax(
            capped.mask_fill(visible.bool_not().unsqueeze::<4>(), f32::NEG_INFINITY),
            3,
        );
        assert_tensors_close(
            &csa.attention_weights(input.clone(), &r_emb),
            &expected,
            Tolerance::default(),
        );

        let plain: CausalSelfAttention =
            CausalSelfAttentionConfig::new(n_heads, n_kv_heads, d_model).init(0, &device);
        assert!(plain.score_scale.is_none() && plain.attn_softcap.is_none());
    }

    /// A chunk of several new tokens after a cached prefix attends as the
    /// uncached pass does: each new token sees the prefix, the earlier new
    /// tokens, and itself.
    #[test]
    #[serial]
    fn test_csa_cached_chunk_matches_full_pass() {
        let (device, _memory) = guarded_performance_device();

        let [batch, seq_len, d_model] = [2, 6, 16];
        let prefix = 3;

        for output_gate in [
            None,
            Some(AttentionOutputGate::Elementwise),
            Some(AttentionOutputGate::Headwise),
            Some(AttentionOutputGate::ElementwiseProjected),
        ] {
            let csa: CausalSelfAttention = CausalSelfAttentionConfig::new(4, 2, d_model)
                .with_output_gate(output_gate)
                .init(0, &device);
            let r_emb: RotaryEmbedding =
                RotaryEmbeddingConfig::new(seq_len, csa.head_dim()).init(&device);
            let input =
                seeded_tensor::<3>(1, [batch, seq_len, d_model], Distribution::Default, &device);

            let full = csa.forward(input.clone(), &r_emb, &mut None);

            let mut cache: KVCache =
                KVCacheConfig::new(batch, csa.n_kv_heads(), seq_len, csa.head_dim(), 1)
                    .init(&device);
            let head = csa.forward(
                input.clone().slice(s![.., ..prefix]),
                &r_emb.clip_range(0..prefix),
                &mut Some(&mut cache),
            );
            let chunk = csa.forward(
                input.slice(s![.., prefix..]),
                &r_emb.clip_range(prefix..seq_len),
                &mut Some(&mut cache),
            );

            assert_tensors_close(
                &head,
                &full.clone().slice(s![.., ..prefix]),
                Tolerance::default(),
            );
            assert_tensors_close(&chunk, &full.slice(s![.., prefix..]), ROUNDING);
        }
    }

    /// Heads wider than `d_model / n_heads` project to and from
    /// `n_heads * head_dim`; every norm placement keeps the shape.
    #[test]
    #[serial]
    fn test_explicit_head_dim() {
        use crate::{
            blocks::transformers::embedding::RotaryEmbeddingConfig,
            burner::module::ModuleInit,
            support::testing::cpu_device,
        };
        let device = cpu_device();
        for placement in [
            QkNormPlacement::AfterRope,
            QkNormPlacement::BeforeRope,
            QkNormPlacement::Projection,
        ] {
            let cfg = CausalSelfAttentionConfig::new(2, 1, 12)
                .with_head_dim(Some(8))
                .with_qk_norm(placement);
            assert_eq!(cfg.head_dim(), 8);
            let attn = cfg.init(0, &device);
            assert_eq!(attn.n_heads(), 2);
            assert_eq!(attn.n_kv_heads(), 1);
            assert_eq!(attn.c_proj.weight.dims(), [16, 12]);
            let r_emb = RotaryEmbeddingConfig::new(5, 8).init(&device);
            let y = attn.forward(Tensor::zeros([2, 5, 12], &device), &r_emb, &mut None);
            assert_eq!(y.dims(), [2, 5, 12]);
        }
    }

    /// A config non-default in every field, and the layer built from it,
    /// answer the meta alike, and the layer builds what the config names.
    #[test]
    #[serial]
    fn test_meta_and_options() {
        let device = cpu_device();
        let cfg = CausalSelfAttentionConfig::new(4, 2, 12)
            .with_head_dim(Some(5))
            .with_norm(None)
            .with_qk_norm(QkNormPlacement::BeforeRope)
            .with_qkv_bias(true)
            .with_key_bias(Some(false))
            .with_output_bias(true)
            .with_sliding_window(Some(3));
        let csa: CausalSelfAttention = cfg.init(1, &device);
        assert_meta!([cfg, csa] agree => d_model, n_heads, n_kv_heads, head_dim);
        assert_eq!(csa.qk_norm, cfg.qk_norm);
        assert_eq!(csa.sliding_window, cfg.sliding_window);
        assert!(csa.q_norm.is_none() && csa.k_norm.is_none());
        assert!(csa.c_q.bias.is_some());
        assert!(!cfg.key_bias());
        assert!(csa.c_k.bias.is_none());
        assert!(csa.c_v.bias.is_some());
        assert!(csa.c_proj.bias.is_some());

        let defaults: CausalSelfAttention =
            CausalSelfAttentionConfig::new(4, 2, 12).init(0, &device);
        assert!(defaults.q_norm.is_some() && defaults.k_norm.is_some());
        for linear in [
            &defaults.c_q,
            &defaults.c_k,
            &defaults.c_v,
            &defaults.c_proj,
        ] {
            assert!(linear.bias.is_none());
        }
        assert_eq!(defaults.sliding_window, None);
    }

    /// Under an output gate, `c_q` holds each head's queries, then its
    /// gates: the forward is the ungated attention over the query columns,
    /// times `σ` of the gate columns, before `c_proj`. With `c_proj` the
    /// identity, the two outputs differ by exactly that factor.
    #[test]
    #[serial]
    fn test_output_gate() {
        let device = cpu_device();
        let (batch, seq_len, d_model, n_heads, n_kv_heads) = (2, 5, 16, 4, 2);
        let cfg = CausalSelfAttentionConfig::new(n_heads, n_kv_heads, d_model);
        let mut gated: CausalSelfAttention = cfg
            .clone()
            .with_output_gate(Some(AttentionOutputGate::Elementwise))
            .init(0, &device);
        assert!(gated.c_gate.is_none());
        let d = gated.head_dim();
        assert_eq!(gated.c_q.weight.dims(), [d_model, 2 * n_heads * d]);
        assert_eq!(gated.n_heads(), n_heads);
        assert_eq!(gated.n_kv_heads(), n_kv_heads);

        let identity = Param::from_tensor(Tensor::<2>::eye(d_model, &device));
        gated.c_proj.weight = identity.clone();
        let w = gated.c_q.weight.val().reshape([d_model, n_heads, 2 * d]);
        let query_cols = w
            .clone()
            .slice(s![.., .., ..d])
            .reshape([d_model, n_heads * d]);
        let gate_cols = w.slice(s![.., .., d..]).reshape([d_model, n_heads * d]);

        let mut plain: CausalSelfAttention = cfg.init(0, &device);
        plain.c_q.weight = Param::from_tensor(query_cols);
        plain.c_k = gated.c_k.clone();
        plain.c_v = gated.c_v.clone();
        plain.q_norm = gated.q_norm.clone();
        plain.k_norm = gated.k_norm.clone();
        plain.c_proj.weight = identity;

        let r_emb = RotaryEmbeddingConfig::new(seq_len, d).init(&device);
        let input =
            seeded_tensor::<3>(8, [batch, seq_len, d_model], Distribution::Default, &device);
        let gate = burn::tensor::activation::sigmoid(input.clone().matmul(gate_cols.unsqueeze()));
        let expected = plain.forward(input.clone(), &r_emb, &mut None) * gate;
        let actual = gated.forward(input.clone(), &r_emb, &mut None);
        assert_tensors_close(&actual, &expected, ROUNDING);

        // The weights the gate follows are the ungated attention's.
        assert_tensors_close(
            &gated.attention_weights(input.clone(), &r_emb),
            &plain.attention_weights(input, &r_emb),
            Tolerance::default(),
        );
    }

    /// A headwise gate scales each head's whole output by one sigmoid, read
    /// from the attention's input through `c_gate`, and leaves the queries
    /// and the weights the ungated attention's.
    #[test]
    #[serial]
    fn test_headwise_output_gate() {
        let device = cpu_device();
        let (batch, seq_len, d_model, n_heads, n_kv_heads) = (2, 5, 16, 4, 2);
        let cfg = CausalSelfAttentionConfig::new(n_heads, n_kv_heads, d_model);
        let mut gated: CausalSelfAttention = cfg
            .clone()
            .with_output_gate(Some(AttentionOutputGate::Headwise))
            .init(0, &device);
        let d = gated.head_dim();
        assert_eq!(gated.c_q.weight.dims(), [d_model, n_heads * d]);
        let c_gate = gated.c_gate.clone().expect("a headwise gate's projection");
        assert_eq!(c_gate.weight.dims(), [d_model, n_heads]);
        assert!(c_gate.bias.is_none());

        let identity = Param::from_tensor(Tensor::<2>::eye(d_model, &device));
        gated.c_proj.weight = identity.clone();
        let mut plain: CausalSelfAttention = cfg.init(0, &device);
        plain.c_q = gated.c_q.clone();
        plain.c_k = gated.c_k.clone();
        plain.c_v = gated.c_v.clone();
        plain.q_norm = gated.q_norm.clone();
        plain.k_norm = gated.k_norm.clone();
        plain.c_proj.weight = identity;

        let r_emb = RotaryEmbeddingConfig::new(seq_len, d).init(&device);
        let input =
            seeded_tensor::<3>(5, [batch, seq_len, d_model], Distribution::Default, &device);
        // [B, T, H, 1]: one gate per head.
        let gate = burn::tensor::activation::sigmoid(
            input.clone().matmul(c_gate.weight.val().unsqueeze()),
        )
        .unsqueeze_dim::<4>(3);
        let expected = (plain
            .forward(input.clone(), &r_emb, &mut None)
            .reshape([batch, seq_len, n_heads, d])
            * gate)
            .reshape([batch, seq_len, n_heads * d]);
        let actual = gated.forward(input.clone(), &r_emb, &mut None);
        assert_tensors_close(&actual, &expected, ROUNDING);
        assert_tensors_close(
            &gated.attention_weights(input.clone(), &r_emb),
            &plain.attention_weights(input, &r_emb),
            Tolerance::default(),
        );
    }

    /// A projected elementwise gate scales each output channel by its own
    /// sigmoid, read from the attention's input through `c_gate` `[D, H d]`,
    /// and leaves the queries and the weights the ungated attention's.
    #[test]
    #[serial]
    fn test_elementwise_projected_output_gate() {
        let device = cpu_device();
        let (batch, seq_len, d_model, n_heads, n_kv_heads) = (2, 5, 16, 4, 2);
        let cfg = CausalSelfAttentionConfig::new(n_heads, n_kv_heads, d_model);
        let mut gated: CausalSelfAttention = cfg
            .clone()
            .with_output_gate(Some(AttentionOutputGate::ElementwiseProjected))
            .init(0, &device);
        let d = gated.head_dim();
        assert_eq!(gated.c_q.weight.dims(), [d_model, n_heads * d]);
        let c_gate = gated.c_gate.clone().expect("a projected gate's projection");
        assert_eq!(c_gate.weight.dims(), [d_model, n_heads * d]);
        assert!(c_gate.bias.is_none());

        let identity = Param::from_tensor(Tensor::<2>::eye(d_model, &device));
        gated.c_proj.weight = identity.clone();
        let mut plain: CausalSelfAttention = cfg.init(0, &device);
        plain.c_q = gated.c_q.clone();
        plain.c_k = gated.c_k.clone();
        plain.c_v = gated.c_v.clone();
        plain.q_norm = gated.q_norm.clone();
        plain.k_norm = gated.k_norm.clone();
        plain.c_proj.weight = identity;

        let r_emb = RotaryEmbeddingConfig::new(seq_len, d).init(&device);
        let input =
            seeded_tensor::<3>(6, [batch, seq_len, d_model], Distribution::Default, &device);
        // [B, T, H d]: one gate per output channel.
        let gate = burn::tensor::activation::sigmoid(
            input.clone().matmul(c_gate.weight.val().unsqueeze()),
        );
        let expected = plain.forward(input.clone(), &r_emb, &mut None) * gate;
        let actual = gated.forward(input.clone(), &r_emb, &mut None);
        assert_tensors_close(&actual, &expected, ROUNDING);
        assert_tensors_close(
            &gated.attention_weights(input.clone(), &r_emb),
            &plain.attention_weights(input, &r_emb),
            Tolerance::default(),
        );
    }

    /// Under [`QkNormPlacement::Projection`] the norms span the whole
    /// projections (`n_heads * head_dim` for the queries, `n_kv_heads *
    /// head_dim` for the keys), and a query or key is its projection
    /// RMS-normalized over that width with its gain, then split into heads
    /// and rotated; per head, the norms stay `head_dim` wide.
    #[test]
    #[serial]
    fn test_projection_qk_norm() {
        let device = cpu_device();
        let (batch, seq_len, d_model, n_heads, n_kv_heads, head_dim) = (2, 5, 16, 4, 2, 6);
        let cfg = CausalSelfAttentionConfig::new(n_heads, n_kv_heads, d_model)
            .with_head_dim(Some(head_dim))
            .with_qk_norm(QkNormPlacement::Projection);
        let mut attn: CausalSelfAttention = cfg.init(0, &device);
        let rms = |norm: &mut Option<BunsenNormalization>, seed| match norm {
            Some(BunsenNormalization::Rms(n)) => {
                n.gamma = Param::from_tensor(seeded_tensor::<1>(
                    seed,
                    n.gamma.dims(),
                    Distribution::Uniform(0.5, 1.5),
                    &device,
                ));
                (n.gamma.val(), n.epsilon)
            }
            other => panic!("an RMS QK-norm: {other:?}"),
        };
        let (q_gain, q_eps) = rms(&mut attn.q_norm, 3);
        let (k_gain, k_eps) = rms(&mut attn.k_norm, 4);
        assert_eq!(q_gain.dims(), [n_heads * head_dim]);
        assert_eq!(k_gain.dims(), [n_kv_heads * head_dim]);

        let r_emb = RotaryEmbeddingConfig::new(seq_len, head_dim).init(&device);
        let input =
            seeded_tensor::<3>(5, [batch, seq_len, d_model], Distribution::Default, &device);
        let (q, k, _) = attn.queries_keys(input.clone(), &r_emb);

        let expected = |x: Tensor<3>, gain: Tensor<1>, eps: f64, heads: usize| {
            let scale = (x.clone().square().mean_dim(2) + eps).sqrt();
            let y = x / scale * gain.unsqueeze::<3>();
            r_emb
                .apply(y.reshape([batch, seq_len, heads, head_dim]))
                .swap_dims(1, 2)
        };
        assert_tensors_close(
            &q,
            &expected(attn.c_q.forward(input.clone()), q_gain, q_eps, n_heads),
            Tolerance::default(),
        );
        assert_tensors_close(
            &k,
            &expected(attn.c_k.forward(input), k_gain, k_eps, n_kv_heads),
            Tolerance::default(),
        );

        for placement in [QkNormPlacement::AfterRope, QkNormPlacement::BeforeRope] {
            let per_head: CausalSelfAttention =
                cfg.clone().with_qk_norm(placement).init(0, &device);
            for norm in [&per_head.q_norm, &per_head.k_norm] {
                match norm {
                    Some(BunsenNormalization::Rms(n)) => assert_eq!(n.gamma.dims(), [head_dim]),
                    other => panic!("an RMS QK-norm: {other:?}"),
                }
            }
        }
    }

    /// A query gain scales each head's scores by `|g_h|`: head `h`'s weights
    /// are those of the ungained attention with its scores scaled by
    /// `|g_h| / sqrt(d)`, a negative gain as its absolute value; the output
    /// is the per-head mixture of those.
    #[test]
    #[serial]
    fn test_query_gain() {
        let device = cpu_device();
        let (batch, seq_len, d_model, n_heads, n_kv_heads) = (2, 5, 16, 4, 2);
        let cfg = CausalSelfAttentionConfig::new(n_heads, n_kv_heads, d_model)
            .with_qk_norm(QkNormPlacement::BeforeRope);
        let unit: CausalSelfAttention = cfg.clone().with_query_gain(true).init(0, &device);
        assert_eq!(
            unit.query_gain.as_ref().unwrap().val().into_data(),
            Tensor::<1>::ones([n_heads], &device).into_data(),
            "initialized to ones"
        );
        assert!(cfg.init(0, &device).query_gain.is_none());

        let gains = [-2.0f32, 0.5, 1.5, 3.0];
        let mut gained = unit;
        gained.query_gain = Some(Param::from_tensor(Tensor::from_data(gains, &device)));
        let d = gained.head_dim();
        let r_emb = RotaryEmbeddingConfig::new(seq_len, d).init(&device);
        let input =
            seeded_tensor::<3>(9, [batch, seq_len, d_model], Distribution::Default, &device);
        let weights = gained.attention_weights(input.clone(), &r_emb);
        for (h, g) in gains.iter().enumerate() {
            let mut plain: CausalSelfAttention = cfg
                .clone()
                .with_score_scale(Some(f64::from(g.abs()) / (d as f64).sqrt()))
                .init(0, &device);
            plain.c_q = gained.c_q.clone();
            plain.c_k = gained.c_k.clone();
            plain.c_v = gained.c_v.clone();
            plain.q_norm = gained.q_norm.clone();
            plain.k_norm = gained.k_norm.clone();
            assert_tensors_close(
                &weights.clone().slice(s![.., h..h + 1]),
                &plain
                    .attention_weights(input.clone(), &r_emb)
                    .slice(s![.., h..h + 1]),
                Tolerance::default(),
            );
        }
    }

    fn windowed(window: usize) -> (CausalSelfAttention, RotaryEmbedding, Tensor<3>) {
        let device = cpu_device();
        let csa: CausalSelfAttention = CausalSelfAttentionConfig::new(4, 2, 16)
            .with_norm(None)
            .with_qkv_bias(true)
            .with_key_bias(Some(false))
            .with_output_bias(true)
            .with_sliding_window(Some(window))
            .init(0, &device);
        let r_emb = RotaryEmbeddingConfig::new(9, csa.head_dim()).init(&device);
        let input = seeded_tensor::<3>(7, [2, 9, 16], Distribution::Default, &device);
        (csa, r_emb, input)
    }

    /// Under a sliding window, each query's output is the output an
    /// unwindowed pass computes over only the window ending at it: the
    /// window masks exactly the keys it should.
    #[test]
    #[serial]
    fn test_sliding_window_is_the_window_alone() {
        let window = 3;
        let (csa, r_emb, input) = windowed(window);
        let full = csa.forward(input.clone(), &r_emb, &mut None);

        let mut unwindowed = csa.clone();
        unwindowed.sliding_window = None;
        for i in 0..9 {
            let start = (i + 1usize).saturating_sub(window);
            let alone = unwindowed.forward(
                input.clone().slice(s![.., start..=i]),
                &r_emb.clip_range(start..i + 1),
                &mut None,
            );
            assert_tensors_close(
                &full.clone().slice(s![.., i..=i]),
                &alone.slice(s![.., i - start..=i - start]),
                Tolerance::default(),
            );
        }

        // The weights agree: zero outside the window, each row a
        // distribution.
        let weights = csa.attention_weights(input, &r_emb);
        let sums = weights.clone().sum_dim(3);
        assert_tensors_close(&sums, &Tensor::ones_like(&sums), REORDER);
        let outside = weights.clone().triu(1).abs().max().into_scalar::<f32>()
            + weights
                .tril(-(window as i64))
                .abs()
                .max()
                .into_scalar::<f32>();
        assert_eq!(outside, 0.0);
    }

    /// A windowed decode through the cache, one token at a time or a chunk
    /// after a prefix, is the windowed uncached pass.
    #[test]
    #[serial]
    fn test_sliding_window_through_the_cache() {
        let (csa, r_emb, input) = windowed(3);
        let full = csa.forward(input.clone(), &r_emb, &mut None);

        let mut cache: KVCache =
            KVCacheConfig::new(2, 2, 9, csa.head_dim(), 1).init(&input.device());
        let steps: Vec<Tensor<3>> = (0..9)
            .map(|i| {
                csa.forward(
                    input.clone().slice(s![.., i..=i]),
                    &r_emb.clip_range(i..i + 1),
                    &mut Some(&mut cache),
                )
            })
            .collect();
        assert_tensors_close(&Tensor::cat(steps, 1), &full, ROUNDING);

        let mut cache: KVCache =
            KVCacheConfig::new(2, 2, 9, csa.head_dim(), 1).init(&input.device());
        let head = csa.forward(
            input.clone().slice(s![.., ..4]),
            &r_emb.clip_range(0..4),
            &mut Some(&mut cache),
        );
        let chunk = csa.forward(
            input.slice(s![.., 4..]),
            &r_emb.clip_range(4..9),
            &mut Some(&mut cache),
        );
        assert_tensors_close(
            &Tensor::cat(vec![head, chunk], 1),
            &full,
            Tolerance::default(),
        );
    }

    /// Talking heads take a bidirectional mask over the query heads, with no
    /// window, soft-cap or position bias.
    #[test]
    fn test_talking_heads_conflicts_are_illegal() {
        let base = || {
            CausalSelfAttentionConfig::new(4, 4, 16)
                .with_mask(AttentionMask::Bidirectional)
                .with_talking_heads(true)
        };
        assert!(base().try_validate().is_ok());
        for (config, field) in [
            (base().with_mask(AttentionMask::Causal), "mask"),
            (base().with_sliding_window(Some(3)), "sliding_window"),
            (
                CausalSelfAttentionConfig::new(4, 2, 16)
                    .with_mask(AttentionMask::Bidirectional)
                    .with_talking_heads(true),
                "n_kv_heads",
            ),
            (base().with_attn_softcap(Some(50.0)), "attn_softcap"),
            (
                base().with_position_bias(Some(GridPositionBiasConfig::new([2, 2]))),
                "position_bias",
            ),
        ] {
            ErrorMatcher::constraint()
                .message_contains(field)
                .message_contains("talking heads take")
                .assert_err(&config.try_validate());
        }
    }
}
