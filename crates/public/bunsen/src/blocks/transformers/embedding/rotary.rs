//! # Rotary Embedding

use alloc::{
    string::ToString,
    vec::Vec,
};
use core::ops::Range;

use burn::{
    Tensor,
    config::Config,
    module::Module,
    prelude::s,
    tensor::{
        DType,
        Device,
        FloatDType,
        bf16,
        f16,
    },
};
// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

use crate::{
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
    ops::embedding::{
        RotaryTableDTypePolicy,
        frequency_table_range,
        inverse_frequency_table,
    },
};

/// Common meta for [`RotaryEmbedding`] and [`RotaryEmbeddingConfig`].
pub trait RotaryEmbeddingMeta {
    /// Returns the sequence length.
    fn seq_len(&self) -> usize;

    /// Returns the head dimension.
    fn head_dim(&self) -> usize;

    /// Returns the number of leading head dimensions rotated; the rest pass
    /// through unrotated.
    fn rotary_dim(&self) -> usize {
        self.head_dim()
    }
}

/// Config for [`RotaryEmbedding`].
///
/// ## Discussion
///
/// The options here follow the rotary embeddings of several model families:
///
/// - Qwen3.5's `partial_rotary_factor` of 0.25 rotates 64 of a head's 256
///   dimensions (a [`RotaryEmbeddingConfig`] `rotary_dim` of 64).
/// - nanochat's 2025 model keeps its tables in bf16
///   ([`RotaryEmbeddingConfig::table_dtype`]).
/// - ZONOS3 rotates half inputs in f32 ([`RotaryEmbeddingConfig::widening`]).
/// - Gemma 3's global table scales its frequencies by [`RopeScaling::Linear`]
///   at 8; Llama 3.1's and 3.2's by [`RopeScaling::NtkByParts`] (factor 8 and
///   32, over a pretraining context of 8192); `MiniCPM` 4's, `VoxCPM`'s and
///   Phi-3's by [`RopeScaling::LongRope`], a factor per frequency.
/// - [`RotaryDirection::Reverse`] is nanochat's convention;
///   [`RotaryDirection::Forward`] is the `RoFormer` convention, Llama's and
///   Qwen's.
/// - [`RotaryPairLayout::Halves`] is Llama's, Qwen's and nanochat's layout;
///   [`RotaryPairLayout::Interleaved`] is `RoFormer`'s original, Meta's Llama
///   reference's, `DeepSeek`'s (`rope_interleave`) and ZONOS3's.
/// - Whisper's audio encoder, whose input carries absolute positions, attends
///   under an [`unrotated`](RotaryEmbeddingConfig::unrotated) rotary.
/// - `transformers` spreads the frequencies over `head_dim *
///   partial_rotary_factor`, as [`rotary_dim`](Self::rotary_dim) does over its
///   dimensions; it casts `cos` and `sin` to `x.dtype`, as
///   [`apply`](RotaryEmbedding::apply) casts the tables to its input's dtype;
///   and it rotates in the input's dtype, as [`Widening::NONE`] does.
#[derive(Config, Debug)]
pub struct RotaryEmbeddingConfig {
    /// Sequence Length: the positions the table covers, from
    /// [`start`](Self::start).
    pub seq_len: usize,

    /// Head Dimension.
    ///
    /// This must be even.
    pub head_dim: usize,

    /// The leading head dimensions rotated, `[..rotary_dim]`; the rest,
    /// `[rotary_dim..]`, pass through unrotated (partial rotary: a quarter
    /// of 256 rotates 64). The frequencies are spread over `rotary_dim`.
    /// `None` rotates all of
    /// `head_dim`; `Some(0)` rotates none, an attention without rotary
    /// positions ([`unrotated`](Self::unrotated)). It must be even and at
    /// most `head_dim`.
    #[config(default = "None")]
    pub rotary_dim: Option<usize>,

    /// The base, `θ`: the frequencies are `θ^(-2i / d)`. Any positive,
    /// finite value; upstream configs give fractional ones.
    #[config(default = 10000.0)]
    pub base: f64,

    /// The rotation's sign convention.
    #[config(default = "RotaryDirection::Reverse")]
    pub direction: RotaryDirection,

    /// Which head dimensions pair up to turn together.
    #[config(default = "RotaryPairLayout::Halves")]
    pub pair_layout: RotaryPairLayout,

    /// The dtype the `cos` / `sin` tables are kept in. They are computed in
    /// f32 whatever the device's default float, then rounded to this: for a
    /// model trained with tables in a narrower dtype. `None` keeps them in
    /// f32, exact. On a device
    /// without the dtype (wgpu has no bf16), a narrower one's rounded values
    /// are kept in f32, which holds them exactly, and a wider one is not
    /// kept ([`RotaryTableDTypePolicy`]).
    /// [`apply`](RotaryEmbedding::apply) casts them to its input's dtype.
    #[config(default = "None")]
    pub table_dtype: Option<FloatDType>,

    /// The dtype the rotation runs in, from the input's: the input and the
    /// tables widened, the rotated dimensions narrowed back to the input's
    /// dtype. [`Widening::NONE`] rotates in the input's dtype.
    #[config(default = "Widening::NONE")]
    pub widening: Widening,

    /// How the frequencies are scaled for a longer context.
    #[config(default = "RopeScaling::None")]
    pub scaling: RopeScaling,

    /// The first position the table covers: it covers `start..start +
    /// seq_len`. 0 for a whole sequence; a stream's tables start where its
    /// call does.
    #[config(default = 0)]
    pub start: usize,
}

/// How a rotary embedding's frequencies are scaled for a longer context.
///
/// ## Discussion
///
/// - The kinds are `transformers`' `rope_type` (`rope_scaling` in older
///   configs): `default` is [`None`](Self::None), `linear`
///   [`Linear`](Self::Linear), `llama3` [`NtkByParts`](Self::NtkByParts),
///   `yarn` [`Yarn`](Self::Yarn) and `longrope` [`LongRope`](Self::LongRope).
///   An `original_context` is its `original_max_position_embeddings`, and a
///   `context` its `max_position_embeddings`.
/// - NTK-by-parts interpolation is from `YaRN`'s paper (Peng et al. 2023), and
///   Llama 3.1 and 3.2 extend their context with it: Llama 3.1's is a factor of
///   8 over a context of 8192, its band from 1 to 4; Llama 3.2's a factor of
///   32.
/// - `YaRN` is Peng et al.'s (2023). Its attention factor multiplies the tables
///   as `transformers` scales `cos` and `sin`. Qwen3's long-context recipe is a
///   factor of 4 over a context of 32768; gpt-oss's a factor of 32 over 4096,
///   untruncated.
/// - [`yarn`](Self::yarn)'s defaults are `transformers`', and
///   [`yarn_mscale`](Self::yarn_mscale) is its `get_mscale`. `DeepSeek`'s
///   `mscale` and `mscale_all_dim` are the two magnitudes of
///   [`yarn_mscale`](Self::yarn_mscale)'s ratio.
/// - `LongRoPE` is [Ding et al. 2024][ref:ding2024longrope]'s: factors found by
///   search, one per frequency, a short list for the pretraining context and a
///   long one past it. `MiniCPM` 4 (and `VoxCPM`, on it) chooses the list once,
///   by the context the model is built for, as [`LongRope`](Self::LongRope)
///   does; `transformers`' Phi-3 switches lists by the running sequence's
///   length, which is not modelled. Its attention factor,
///   [`long_rope_attention_factor`](Self::long_rope_attention_factor), is
///   `MiniCPM`'s and `transformers`'.
///
/// [ref:ding2024longrope]: https://arxiv.org/abs/2402.13753
#[derive(Config, Debug, PartialEq)]
pub enum RopeScaling {
    /// None.
    None,

    /// Every inverse frequency divided by `factor`: the positions stretched
    /// `factor` times.
    Linear {
        /// The factor.
        factor: f64,
    },

    /// NTK-by-parts interpolation. By each frequency's wavelength `λ = 2π / f`
    /// against the pretraining context `C`, `r = C / λ`: a frequency of `r <
    /// low_freq_factor` is divided by `factor`, one of `r > high_freq_factor`
    /// kept, and one between blended, `(1 - γ) f / factor + γ f` with `γ = (r -
    /// low_freq_factor) / (high_freq_factor - low_freq_factor)`.
    NtkByParts {
        /// The factor the low frequencies are divided by.
        factor: f64,

        /// The ratio `r` under which a frequency is divided.
        low_freq_factor: f64,

        /// The ratio `r` over which a frequency is kept.
        high_freq_factor: f64,

        /// The context the model was pretrained on, `C`.
        original_context: usize,
    },

    /// `YaRN`: NTK-by-parts with its ramp over the dimension index, and an
    /// attention factor.
    ///
    /// A frequency pair `i` of `d / 2` is kept below the index whose
    /// wavelength fits `beta_fast` turns into the pretraining context `C`,
    /// divided by `factor` past the one that fits `beta_slow`, and blended
    /// between by a linear ramp over `i` (the bounds, at `C d ln(C / 2π β) /
    /// 2 ln base`, rounded outwards to whole indices when `truncate`). The
    /// rotary tables are then multiplied by `attention_factor`, which scales
    /// every attention logit by its square. [`RopeScaling::yarn`] builds one
    /// at the usual defaults.
    Yarn {
        /// The factor the low frequencies are divided by.
        factor: f64,

        /// The context the model was pretrained on, `C`.
        original_context: usize,

        /// The turns in `C` under which a frequency is kept (32 by default).
        beta_fast: f64,

        /// The turns in `C` over which a frequency is divided (1 by default).
        beta_slow: f64,

        /// Whether the ramp's bounds round outwards to whole indices (by
        /// default).
        truncate: bool,

        /// The factor the rotary tables are multiplied by
        /// ([`yarn_mscale`](RopeScaling::yarn_mscale) of `factor` by default).
        attention_factor: f64,
    },

    /// `LongRoPE`: each frequency divided by a factor of its own, from one of
    /// two lists, and an attention factor.
    ///
    /// Frequency pair `i` of `R / 2` is divided by `long_factor[i]` when
    /// `context` exceeds the pretraining context `original_context`, else by
    /// `short_factor[i]`. The rotary tables are then multiplied by
    /// `attention_factor`. Each list holds `R / 2` factors: a
    /// [`RotaryEmbeddingConfig`] that rotates and whose lists do not is
    /// refused at init.
    /// [`RopeScaling::long_rope`] builds one with the default attention
    /// factor.
    LongRope {
        /// The factors within the pretraining context, one per frequency pair.
        short_factor: Vec<f64>,

        /// The factors past the pretraining context, one per frequency pair.
        long_factor: Vec<f64>,

        /// The context the model was pretrained on.
        original_context: usize,

        /// The context the model is built for: the long factors apply when it
        /// exceeds `original_context`.
        context: usize,

        /// The factor the rotary tables are multiplied by
        /// ([`long_rope_attention_factor`](RopeScaling::long_rope_attention_factor)
        /// of `context / original_context` by default).
        attention_factor: f64,
    },
}

impl RopeScaling {
    /// `YaRN` at `factor` over a pretraining context of `original_context`,
    /// at the usual defaults: `beta_fast` 32, `beta_slow` 1, truncated, and
    /// the attention factor
    /// [`yarn_mscale(factor, 1.0)`](Self::yarn_mscale).
    pub fn yarn(
        factor: f64,
        original_context: usize,
    ) -> Self {
        Self::Yarn {
            factor,
            original_context,
            beta_fast: 32.0,
            beta_slow: 1.0,
            truncate: true,
            attention_factor: Self::yarn_mscale(factor, 1.0),
        }
    }

    /// `YaRN`'s magnitude correction at `scale`: `0.1 mscale ln(scale) + 1`,
    /// or 1 for a `scale` of at most 1. A model's attention factor is
    /// `yarn_mscale(factor, 1.0)`, or, with a magnitude `m` for the tables
    /// and `m_all` for every dimension, the ratio
    /// `yarn_mscale(factor, m) / yarn_mscale(factor, m_all)`.
    pub fn yarn_mscale(
        scale: f64,
        mscale: f64,
    ) -> f64 {
        if scale <= 1.0 {
            1.0
        } else {
            0.1 * mscale * scale.ln() + 1.0
        }
    }

    /// `LongRoPE` with `short_factor` and `long_factor` over a pretraining
    /// context of `original_context`, for a model built for `context`, at
    /// the default attention factor:
    /// [`long_rope_attention_factor(context / original_context,
    /// original_context)`](Self::long_rope_attention_factor).
    pub fn long_rope(
        short_factor: Vec<f64>,
        long_factor: Vec<f64>,
        original_context: usize,
        context: usize,
    ) -> Self {
        Self::LongRope {
            short_factor,
            long_factor,
            original_context,
            context,
            attention_factor: Self::long_rope_attention_factor(
                context as f64 / original_context as f64,
                original_context,
            ),
        }
    }

    /// `LongRoPE`'s magnitude correction at `scale` over a pretraining
    /// context of `original_context`: `sqrt(1 + ln(scale) /
    /// ln(original_context))`, or 1 for a `scale` of at most 1.
    pub fn long_rope_attention_factor(
        scale: f64,
        original_context: usize,
    ) -> f64 {
        if scale <= 1.0 {
            1.0
        } else {
            (1.0 + scale.ln() / (original_context as f64).ln()).sqrt()
        }
    }

    /// The factor the rotary tables are multiplied by: `YaRN`'s or
    /// `LongRoPE`'s attention factor, else 1.
    pub fn attention_factor(&self) -> f64 {
        match self {
            Self::Yarn {
                attention_factor, ..
            }
            | Self::LongRope {
                attention_factor, ..
            } => *attention_factor,
            _ => 1.0,
        }
    }

    /// Requires a `LongRoPE`'s factor lists to hold one factor per frequency
    /// pair of a rotary over `rotary_dim` dimensions; every other scaling
    /// fits any.
    fn check_factors(
        &self,
        rotary_dim: usize,
    ) -> BunsenResult<()> {
        if let Self::LongRope {
            short_factor,
            long_factor,
            ..
        } = self
        {
            for (name, factors) in [("short_factor", short_factor), ("long_factor", long_factor)] {
                if factors.len() != rotary_dim / 2 {
                    return Err(ConstraintError::new(
                        "RotaryEmbeddingConfig",
                        format!("scaling.{name}"),
                        Rule::Relation {
                            lhs: (format!("{name}.len()"), factors.len().to_string()),
                            op: "==",
                            rhs: ("rotary_dim / 2".into(), (rotary_dim / 2).to_string()),
                        },
                    )
                    .into());
                }
            }
        }
        Ok(())
    }

    /// The inverse frequencies of a rotary of `base` over `rotary_dim`
    /// dimensions, scaled.
    ///
    /// # Panics
    /// When a `LongRoPE`'s factor lists do not hold `rotary_dim / 2` factors
    /// ([`RotaryEmbeddingConfig`]'s init refuses them).
    pub fn inverse_frequencies(
        &self,
        base: f64,
        rotary_dim: usize,
        device: &Device,
    ) -> Tensor<1> {
        self.check_factors(rotary_dim).ok_or_panic();
        let inv_freq = inverse_frequency_table(base, rotary_dim, device);
        match *self {
            Self::None => inv_freq,
            Self::Linear { factor } => inv_freq.div_scalar(factor),
            Self::NtkByParts {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_context,
            } => {
                // r = C / λ = C f / 2π.
                let ratio = inv_freq
                    .clone()
                    .mul_scalar(original_context as f64 / (2.0 * core::f64::consts::PI));
                let kept = ratio
                    .sub_scalar(low_freq_factor)
                    .div_scalar(high_freq_factor - low_freq_factor)
                    .clamp(0.0, 1.0);
                blend(inv_freq, kept, factor)
            }
            Self::Yarn {
                factor,
                original_context,
                beta_fast,
                beta_slow,
                truncate,
                ..
            } => {
                // The pair index whose wavelength fits `turns` turns in C.
                let d = rotary_dim as f64;
                let index = |turns: f64| {
                    d * (original_context as f64 / (turns * 2.0 * core::f64::consts::PI)).ln()
                        / (2.0 * base.ln())
                };
                let (mut low, mut high) = (index(beta_fast), index(beta_slow));
                if truncate {
                    (low, high) = (low.floor(), high.ceil());
                }
                let (low, mut high) = (low.max(0.0), high.min(d - 1.0));
                if low == high {
                    // As `transformers`, against a zero-width ramp.
                    high += 0.001;
                }
                let kept: Vec<f32> = (0..rotary_dim / 2)
                    .map(|i| 1.0 - ((i as f64 - low) / (high - low)).clamp(0.0, 1.0))
                    .map(|k| k as f32)
                    .collect();
                blend(
                    inv_freq,
                    Tensor::<1>::from_floats(kept.as_slice(), device),
                    factor,
                )
            }
            Self::LongRope {
                ref short_factor,
                ref long_factor,
                original_context,
                context,
                ..
            } => {
                let factors = if context > original_context {
                    long_factor
                } else {
                    short_factor
                };
                let factors: Vec<f32> = factors.iter().map(|&f| f as f32).collect();
                inv_freq / Tensor::<1>::from_floats(factors.as_slice(), device)
            }
        }
    }
}

/// Each inverse frequency `f` between its interpolated value, `f / factor`,
/// and itself, by its weight `γ` in `kept`: `(1 - γ) f / factor + γ f`.
fn blend(
    inv_freq: Tensor<1>,
    kept: Tensor<1>,
    factor: f64,
) -> Tensor<1> {
    inv_freq.clone().div_scalar(factor) * kept.clone().neg().add_scalar(1.0) + inv_freq * kept
}

/// The sign convention of a rotary embedding: which way each pair of head
/// dimensions turns with position.
///
/// The two halves of a head, `x1` and `x2`, are a pair per frequency. A
/// checkpoint is trained under one convention; applying the other rotates
/// every position backwards.
///
/// ## Discussion
///
/// [`Forward`](Self::Forward) is `transformers`' `rotate_half`.
#[derive(Config, Copy, Debug, PartialEq, Eq)]
pub enum RotaryDirection {
    /// `y1 = x1 cos + x2 sin`, `y2 = x2 cos - x1 sin`.
    Reverse,

    /// `y1 = x1 cos - x2 sin`, `y2 = x2 cos + x1 sin`.
    Forward,
}

impl RotaryDirection {
    /// Rotates the halves `x1` and `x2` of `[B, T, H, D/2]` by angles whose
    /// `cos` and `sin` are given, returning the rotated halves.
    pub fn rotate(
        self,
        x1: Tensor<4>,
        x2: Tensor<4>,
        cos: Tensor<4>,
        sin: Tensor<4>,
    ) -> (Tensor<4>, Tensor<4>) {
        // The halves agree; the angles broadcast over the batch and heads.
        #[cfg(any(debug_assertions, test))]
        {
            let [b, t, h, half] =
                crate::contracts::unpack_shape_contract!(["B", "T", "H", "half"], &x1.dims());
            let bindings = [("B", b), ("T", t), ("H", h), ("half", half)];
            crate::contracts::assert_shape_contract_periodically!(
                ["B", "T", "H", "half"],
                &x2.dims(),
                &bindings
            );
            for angle in [&cos, &sin] {
                crate::contracts::assert_shape_contract_periodically!(
                    [_, "T", _, "half"],
                    &angle.dims(),
                    &[("T", t), ("half", half)]
                );
            }
        }
        match self {
            Self::Reverse => (
                x1.clone() * cos.clone() + x2.clone() * sin.clone(),
                x2 * cos - x1 * sin,
            ),
            Self::Forward => (
                x1.clone() * cos.clone() - x2.clone() * sin.clone(),
                x2 * cos + x1 * sin,
            ),
        }
    }
}

/// Which head dimensions of the rotated span `[..R]` a rotary embedding
/// pairs: the two coordinates that turn together by one frequency.
///
/// Both pair the `i`-th frequency with the `i`-th pair; they differ only in
/// where the pair sits in the head. A checkpoint is trained under one layout,
/// and its query and key projections' rows are laid out for it.
///
/// ## Discussion
///
/// [`Halves`](Self::Halves) is `transformers`' `rotate_half`.
#[derive(Config, Copy, Debug, PartialEq, Eq)]
pub enum RotaryPairLayout {
    /// Pair `i` is `(i, i + R/2)`: the head's first half against its second.
    Halves,

    /// Pair `i` is `(2i, 2i + 1)`: adjacent dimensions, the head read as
    /// `R/2` complex numbers.
    Interleaved,
}

impl RotaryPairLayout {
    /// The rotated span `[B, T, H, R]` split into its pairs' coordinates,
    /// `(x1, x2)`, each `[B, T, H, R/2]`.
    pub fn split(
        self,
        span: Tensor<4>,
    ) -> (Tensor<4>, Tensor<4>) {
        let [b, t, h, half] = unpack_shape_contract!(
            ["B", "T", "H", 2 * "half"],
            &span.dims(),
            &["B", "T", "H", "half"]
        );
        match self {
            Self::Halves => {
                let x1 = span.clone().slice_dim(3, s![..half]);
                let x2 = span.slice_dim(3, s![half..]);
                (x1, x2)
            }
            Self::Interleaved => {
                let pairs = span.reshape([b, t, h, half, 2]);
                let x1 = pairs
                    .clone()
                    .slice_dim(4, s![0..1])
                    .reshape([b, t, h, half]);
                let x2 = pairs.slice_dim(4, s![1..2]).reshape([b, t, h, half]);
                (x1, x2)
            }
        }
    }

    /// The pairs' coordinates `(y1, y2)`, each `[B, T, H, R/2]`, joined back
    /// into a span `[B, T, H, R]`: the inverse of [`split`](Self::split).
    pub fn join(
        self,
        y1: Tensor<4>,
        y2: Tensor<4>,
    ) -> Tensor<4> {
        let [b, t, h, half] = unpack_shape_contract!(["B", "T", "H", "half"], &y1.dims());
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["B", "T", "H", "half"],
            &y2.dims(),
            &[("B", b), ("T", t), ("H", h), ("half", half)]
        );
        match self {
            Self::Halves => Tensor::cat(vec![y1, y2], 3),
            Self::Interleaved => Tensor::stack::<5>(vec![y1, y2], 4).reshape([b, t, h, 2 * half]),
        }
    }
}

impl RotaryEmbeddingMeta for RotaryEmbeddingConfig {
    fn seq_len(&self) -> usize {
        self.seq_len
    }

    fn head_dim(&self) -> usize {
        self.head_dim
    }

    fn rotary_dim(&self) -> usize {
        self.rotary_dim.unwrap_or(self.head_dim)
    }
}

impl RotaryEmbeddingConfig {
    /// The rotary of an attention without rotary positions (an encoder whose
    /// input carries absolute positions): it rotates no head
    /// dimension, and [`apply`](RotaryEmbedding::apply) is the identity.
    pub fn unrotated(head_dim: usize) -> Self {
        Self::new(0, head_dim).with_rotary_dim(Some(0))
    }
}

impl ModuleInit<RotaryEmbedding> for RotaryEmbeddingConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<RotaryEmbedding> {
        if !self.head_dim.is_multiple_of(2) {
            return Err(ConstraintError::new(
                "RotaryEmbeddingConfig",
                "head_dim",
                Rule::NotMultiple {
                    value: self.head_dim,
                    of: "2".into(),
                },
            )
            .into());
        }
        let rotary_dim = self.rotary_dim();
        if !rotary_dim.is_multiple_of(2) {
            return Err(ConstraintError::new(
                "RotaryEmbeddingConfig",
                "rotary_dim",
                Rule::NotMultiple {
                    value: rotary_dim,
                    of: "2".into(),
                },
            )
            .into());
        }
        if !(self.base.is_finite() && self.base > 0.0) {
            return Err(ConstraintError::new(
                "RotaryEmbeddingConfig",
                "base",
                Rule::OutOfRange {
                    value: self.base.to_string(),
                    range: "a positive, finite base".into(),
                },
            )
            .into());
        }
        if rotary_dim > self.head_dim {
            return Err(ConstraintError::new(
                "RotaryEmbeddingConfig",
                "rotary_dim",
                Rule::OutOfRange {
                    value: rotary_dim.to_string(),
                    range: format!("0..={}", self.head_dim),
                },
            )
            .into());
        }

        if rotary_dim == 0 {
            // Nothing to rotate: empty tables, which only report the length.
            let empty = || Tensor::<4>::zeros([1, self.seq_len, 1, 0], device);
            return Ok(RotaryEmbedding {
                head_dim: self.head_dim,
                direction: self.direction,
                pair_layout: self.pair_layout,
                widening: self.widening,
                start: self.start,
                cos: empty(),
                sin: empty(),
            });
        }
        self.scaling.check_factors(rotary_dim)?;

        let freq_matrix = frequency_table_range(
            self.start..self.start + self.seq_len,
            self.scaling
                .inverse_frequencies(self.base, rotary_dim, device),
        );

        // Rounded on the host, as the reference rounds, and kept as the
        // policy says.
        let policy = RotaryTableDTypePolicy::new(self.table_dtype, |d| device.supports_dtype(d));
        let round = |t: Tensor<2>| {
            let data = t.into_data();
            let data = match policy.round_to {
                Some(FloatDType::BF16) => data.convert::<bf16>(),
                Some(FloatDType::F16) => data.convert::<f16>(),
                _ => data,
            };
            Tensor::<2>::from_data(data, (device, DType::from(policy.keep_in)))
        };

        // The attention factor (`YaRN`'s, `LongRoPE`'s) scales both tables,
        // before the rounding.
        let magnitude = |t: Tensor<2>| match self.scaling.attention_factor() {
            1.0 => t,
            m => t.mul_scalar(m),
        };
        let cos = round(magnitude(freq_matrix.clone().cos()))
            .set_require_grad(false)
            .unsqueeze_dim::<3>(1)
            .unsqueeze_dim(0);

        let sin = round(magnitude(freq_matrix.sin()))
            .set_require_grad(false)
            .unsqueeze_dim::<3>(1)
            .unsqueeze_dim(0);

        // [1, T, 1, R/2]

        Ok(RotaryEmbedding {
            head_dim: self.head_dim,
            direction: self.direction,
            pair_layout: self.pair_layout,
            widening: self.widening,
            start: self.start,
            cos,
            sin,
        })
    }
}

/// Rotary Embedding Module
///
/// Precomputed rotary positional embedding (`RoPE`). It holds per-position
/// `cos`/`sin` tables and applies position-dependent rotations to the
/// query/key head dimensions via [`apply`](RotaryEmbedding::apply); use
/// [`clip_range`](RotaryEmbedding::clip_range) to restrict it to a
/// sub-range of positions. Construct via [`RotaryEmbeddingConfig`] and
/// `.init(device)`, then call [`apply`](RotaryEmbedding::apply) on a
/// `[B, T, H, D]` tensor. A partial rotary rotates the leading `R` head
/// dimensions ([`rotary_dim`](RotaryEmbeddingMeta::rotary_dim)) and passes
/// the rest through.
///
/// Built by [`RotaryEmbeddingConfig`].
#[derive(Module, Debug)]
pub struct RotaryEmbedding {
    /// Head Dimension, D
    pub head_dim: usize,

    /// The rotation's sign convention.
    #[module(skip)]
    pub direction: RotaryDirection,

    /// Which head dimensions pair up to turn together.
    #[module(skip)]
    pub pair_layout: RotaryPairLayout,

    /// The dtype the rotation runs in ([`RotaryEmbeddingConfig::widening`]).
    #[module(skip)]
    pub widening: Widening,

    /// The first position the tables cover: they cover `start..start + T`.
    pub start: usize,

    /// a `[1, T, 1, R/2]` tensor, `R` the rotated dimensions.
    pub cos: Tensor<4>,

    /// a `[1, T, 1, R/2]` tensor, `R` the rotated dimensions.
    pub sin: Tensor<4>,
}

impl RotaryEmbeddingMeta for RotaryEmbedding {
    fn seq_len(&self) -> usize {
        self.cos.dims()[1]
    }

    fn head_dim(&self) -> usize {
        self.head_dim
    }

    fn rotary_dim(&self) -> usize {
        2 * self.cos.dims()[3]
    }
}

impl crate::burner::module::InputDTypes for RotaryEmbedding {
    /// Its tables' dtype.
    fn preferred_dtype(&self) -> FloatDType {
        FloatDType::from(self.cos.dtype())
    }

    /// Every float dtype: [`apply`](Self::apply) casts its tables to the
    /// input's.
    fn accepts_dtype(
        &self,
        _dtype: FloatDType,
    ) -> bool {
        true
    }
}

impl crate::burner::module::ResultDType for RotaryEmbedding {
    /// The input's.
    fn result_dtype(
        &self,
        input: FloatDType,
    ) -> FloatDType {
        input
    }
}

impl RotaryEmbedding {
    /// Casts the embedding to a different dtype.
    pub fn cast(
        self,
        dtype: DType,
    ) -> Self {
        Self {
            cos: self.cos.cast(dtype),
            sin: self.sin.cast(dtype),
            ..self
        }
    }

    /// The positions the tables cover, `start..start + T`.
    pub fn positions(&self) -> Range<usize> {
        self.start..self.start + self.seq_len()
    }

    /// Clip the embedding to cover only the given range.
    ///
    /// # Arguments
    /// - `range`: the ``start..end`` positions to cover, within
    ///   [`positions`](Self::positions).
    ///
    /// # Returns
    /// - a clipped [`RotaryEmbedding`], starting at `range.start`.
    ///
    /// # Panics
    /// For a range outside the positions the tables cover.
    pub fn clip_range(
        &self,
        range: Range<usize>,
    ) -> Self {
        let covered = self.positions();
        assert!(
            covered.start <= range.start && range.end <= covered.end,
            "rotary positions {range:?} outside the table's {covered:?}"
        );
        let local = range.start - self.start..range.end - self.start;
        Self {
            head_dim: self.head_dim,
            direction: self.direction,
            pair_layout: self.pair_layout,
            widening: self.widening,
            start: range.start,
            cos: self.cos.clone().slice_dim(1, local.clone()),
            sin: self.sin.clone().slice_dim(1, local),
        }
    }

    /// Applies the rotary embedding to the input, in the dtype its
    /// [`widening`](Self::widening) gives the input's: the input and the
    /// tables are cast to it (a no-op when they are in it already), and the
    /// result narrowed back to the input's dtype. The
    /// leading [`rotary_dim`](RotaryEmbeddingMeta::rotary_dim) head
    /// dimensions are rotated, paired as the
    /// [`pair_layout`](Self::pair_layout) says; the rest are passed through.
    ///
    /// # Arguments
    /// - `input`: a `[B, T, H, D]` tensor, in any float dtype.
    ///
    /// # Returns
    /// - a `[B, T, H, D]` tensor.
    pub fn apply(
        &self,
        input: Tensor<4>,
    ) -> Tensor<4> {
        let [b, h] = unpack_shape_contract!(
            ["B", "T", "H", "D"],
            &input.dims(),
            &["B", "H"],
            &[("T", self.seq_len()), ("D", self.head_dim())]
        );
        #[cfg(not(any(debug_assertions, test)))]
        let _ = (b, h);

        let rotary_dim = self.rotary_dim();
        if rotary_dim == 0 {
            return input;
        }
        let pass =
            (rotary_dim < self.head_dim()).then(|| input.clone().slice_dim(3, s![rotary_dim..]));
        let rotated = self.widening.around(input.dtype(), |w| {
            let (x1, x2) = self
                .pair_layout
                .split(w.widen(input.slice_dim(3, s![..rotary_dim])));
            let (y1, y2) = self.direction.rotate(
                x1,
                x2,
                self.cos.clone().cast(w.compute()),
                self.sin.clone().cast(w.compute()),
            );
            self.pair_layout.join(y1, y2)
        });
        let output = match pass {
            Some(pass) => Tensor::cat(vec![rotated, pass], 3),
            None => rotated,
        };

        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["B", "T", "H", "D"],
            &output.dims(),
            &[
                ("B", b),
                ("T", self.seq_len()),
                ("H", h),
                ("D", self.head_dim())
            ]
        );

        output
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
        contracts::assert_shape_contract,
        errors::testing::{
            ErrorMatcher,
            text,
        },
        support::testing::{
            assert_scalar_close,
            cpu_device,
            guarded_performance_device,
            seeded_tensor,
            tensor_to_vec_as,
        },
    };

    /// A linear factor divides every inverse frequency: position `p` of the
    /// scaled table is position `p / factor` of the plain one.
    #[test]
    #[serial]
    fn test_linear_scaling() {
        let device = cpu_device();
        let plain: RotaryEmbedding = RotaryEmbeddingConfig::new(8, 16).init(&device);
        let scaled: RotaryEmbedding = RotaryEmbeddingConfig::new(4, 16)
            .with_scaling(RopeScaling::Linear { factor: 2.0 })
            .init(&device);
        // The angles are the positions times the halved inverse frequencies.
        let inv = inverse_frequency_table(10000.0, 16, &device);
        let expected = crate::ops::embedding::frequency_table(4, inv.div_scalar(2.0)).cos();
        scaled
            .cos
            .clone()
            .reshape([4, 8])
            .into_data()
            .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::default());
        // So the scaled table's position 2 is the plain table's position 1.
        plain
            .cos
            .clone()
            .slice_dim(1, 1..2)
            .into_data()
            .assert_approx_eq::<f32>(
                &scaled.cos.clone().slice_dim(1, 2..3).into_data(),
                Tolerance::default(),
            );
        assert_eq!(
            RotaryEmbeddingConfig::new(1, 2).scaling,
            RopeScaling::None,
            "unscaled by default"
        );
    }

    /// NTK-by-parts at Llama 3.1's settings, as `transformers`'
    /// `_compute_llama3_parameters` computes it, written out in f64: Llama 3.1
    /// 8B's head (128, base 5e5, factor 8, low 1, high 4, context 8192) has
    /// frequencies kept, divided and blended among its 64.
    #[test]
    fn test_ntk_by_parts_scaling() {
        let device = cpu_device();
        let (base, dim) = (500_000.0f64, 128usize);
        let (factor, low, high, context) = (8.0f64, 1.0f64, 4.0f64, 8192.0f64);
        let scaling = RopeScaling::NtkByParts {
            factor,
            low_freq_factor: low,
            high_freq_factor: high,
            original_context: 8192,
        };
        let got: Vec<f32> = tensor_to_vec_as(&scaling.inverse_frequencies(base, dim, &device));
        let (mut kept, mut divided, mut blended) = (0, 0, 0);
        for (i, got) in got.into_iter().enumerate() {
            let f = 1.0 / base.powf((2 * i) as f64 / dim as f64);
            let wavelen = 2.0 * core::f64::consts::PI / f;
            let expected = if wavelen < context / high {
                kept += 1;
                f
            } else if wavelen > context / low {
                divided += 1;
                f / factor
            } else {
                blended += 1;
                let s = (context / wavelen - low) / (high - low);
                (1.0 - s) * f / factor + s * f
            };
            assert_scalar_close(f64::from(got), expected, 1e-6 * expected.max(1e-12));
        }
        assert!(
            kept > 0 && divided > 0 && blended > 0,
            "{kept} {divided} {blended}"
        );
    }

    /// `YaRN`, against `transformers`' own `_compute_yarn_parameters`
    /// (5.19): at Qwen3's long-context recipe, gpt-oss's untruncated one, and
    /// a narrow head under `DeepSeek`'s `mscale`, whose ramp bounds clamp. Each
    /// pins the first and last frequency and every blended one, and the
    /// attention factor; each keeps, blends and divides.
    #[test]
    fn test_yarn_scaling() {
        let device = cpu_device();
        #[allow(clippy::type_complexity)]
        let cases: [(&str, f64, usize, RopeScaling, f64, &[(usize, f64)]); 3] = [
            (
                "qwen3",
                1e6,
                128,
                RopeScaling::yarn(4.0, 32768),
                1.138629436111989,
                &[
                    (0, 1.0),
                    (24, 0.005375321488827467),
                    (25, 0.004131738096475601),
                    (26, 0.0031684227287769318),
                    (27, 0.002423422411084175),
                    (28, 0.0018482765881344676),
                    (29, 0.0014051124453544617),
                    (30, 0.0010643609566614032),
                    (31, 0.000802959781140089),
                    (32, 0.0006029411451891065),
                    (33, 0.0004503235686570406),
                    (34, 0.00033424055436626077),
                    (35, 0.0002462583943270147),
                    (36, 0.0001798411540221423),
                    (37, 0.00012993148993700743),
                    (38, 9.262301318813115e-05),
                    (39, 6.490394298452884e-05),
                    (63, 3.102344408034696e-07),
                ],
            ),
            (
                "gpt-oss",
                150_000.0,
                64,
                RopeScaling::Yarn {
                    factor: 32.0,
                    original_context: 4096,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                    truncate: false,
                    attention_factor: RopeScaling::yarn_mscale(32.0, 1.0),
                },
                1.3465735902799727,
                &[
                    (0, 1.0),
                    (9, 0.031705696135759354),
                    (10, 0.019334999844431877),
                    (11, 0.011592049151659012),
                    (12, 0.006794959306716919),
                    (13, 0.0038603590801358223),
                    (14, 0.002093792660161853),
                    (15, 0.00105260219424963),
                    (16, 0.0004564839182421565),
                    (17, 0.00012931869423482567),
                    (31, 3.023511396804679e-07),
                ],
            ),
            (
                "mscale",
                10_000.0,
                16,
                RopeScaling::Yarn {
                    factor: 40.0,
                    original_context: 64,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                    truncate: true,
                    attention_factor: RopeScaling::yarn_mscale(40.0, 0.707)
                        / RopeScaling::yarn_mscale(40.0, 1.0),
                },
                0.9210423553163399,
                &[
                    (0, 1.0),
                    (1, 0.2134537249803543),
                    (2, 0.034999996423721313),
                    (7, 7.905694474175107e-06),
                ],
            ),
        ];
        for (name, base, dim, scaling, attention, pins) in cases {
            assert_scalar_close(scaling.attention_factor(), attention, 1e-12);
            let got: Vec<f32> = tensor_to_vec_as(&scaling.inverse_frequencies(base, dim, &device));
            for &(i, expected) in pins {
                assert_scalar_close(f64::from(got[i]), expected, 2e-6 * expected);
            }
            let plain: Vec<f32> =
                tensor_to_vec_as(&RopeScaling::None.inverse_frequencies(base, dim, &device));
            let ratios: Vec<f32> = plain.iter().zip(&got).map(|(p, g)| p / g).collect();
            assert!(
                ratios.iter().any(|r| (r - 1.0).abs() < 1e-5)
                    && ratios.iter().any(|r| *r > 1.0 + 1e-3 && *r < 0.999 * 40.0)
                    && ratios
                        .iter()
                        .any(|r| (r / ratios[ratios.len() - 1] - 1.0).abs() < 1e-5),
                "{name}: {ratios:?}"
            );
        }
    }

    /// `YaRN`'s attention factor multiplies both tables; other scalings
    /// leave their magnitude alone.
    #[test]
    #[serial]
    fn test_yarn_attention_factor_scales_the_tables() {
        let device = cpu_device();
        let yarn = RopeScaling::yarn(4.0, 64);
        let scaled: RotaryEmbedding = RotaryEmbeddingConfig::new(6, 16)
            .with_scaling(yarn.clone())
            .init(&device);
        let frequencies = crate::ops::embedding::frequency_table(
            6,
            yarn.inverse_frequencies(10000.0, 16, &device),
        );
        for (table, expected) in [
            (&scaled.cos, frequencies.clone().cos()),
            (&scaled.sin, frequencies.sin()),
        ] {
            table
                .clone()
                .reshape([6, 8])
                .into_data()
                .assert_approx_eq::<f32>(
                    &expected.mul_scalar(yarn.attention_factor()).into_data(),
                    Tolerance::default(),
                );
        }
        assert_eq!(RopeScaling::Linear { factor: 2.0 }.attention_factor(), 1.0);
        assert_eq!(RopeScaling::yarn_mscale(1.0, 1.0), 1.0);
    }

    /// The toy `LongRoPE` of `validation/tools/gen_voxcpm_toy_fixtures.py`:
    /// head 8, its short and long lists apart, at a context of 4096 over
    /// 1024, or of 1024 (the short list).
    fn toy_long_rope(context: usize) -> RopeScaling {
        RopeScaling::long_rope(
            vec![1.0, 1.25, 2.0, 3.5],
            vec![1.0, 1.5, 3.0, 6.0],
            1024,
            context,
        )
    }

    /// `LongRoPE`'s attention factor is `MiniCPM`'s, `sqrt(1 + ln s / ln C)`
    /// (derived: 1.0954451150103321 for the toy's 4096 over 1024,
    /// 1.1902380714238083 for Phi-3's 131072 over 4096), 1 at a scale of at
    /// most 1; [`RopeScaling::long_rope`] defaults to it.
    #[test]
    fn test_long_rope_attention_factor() {
        assert_scalar_close(
            RopeScaling::long_rope_attention_factor(4.0, 1024),
            1.0954451150103321,
            1e-15,
        );
        assert_scalar_close(
            RopeScaling::long_rope_attention_factor(32.0, 4096),
            1.1902380714238083,
            1e-15,
        );
        assert_eq!(RopeScaling::long_rope_attention_factor(1.0, 4096), 1.0);
        assert_eq!(RopeScaling::long_rope_attention_factor(0.5, 4096), 1.0);
        assert_scalar_close(
            toy_long_rope(4096).attention_factor(),
            1.0954451150103321,
            1e-15,
        );
        assert_eq!(toy_long_rope(1024).attention_factor(), 1.0);
    }

    /// `LongRoPE`'s inverse frequencies and tables, against the closed form
    /// in f64: pair `i`'s frequency `θ^(-2i/R)` divided by the long list's
    /// factor past the pretraining context and the short list's within it,
    /// and both tables multiplied by the attention factor.
    #[test]
    #[serial]
    fn test_long_rope_closed_form() {
        let device = cpu_device();
        let (base, dim, len) = (10_000.0f64, 8usize, 64usize);
        for (context, factors, magnitude) in [
            (4096, [1.0, 1.5, 3.0, 6.0], 1.0954451150103321),
            (1024, [1.0, 1.25, 2.0, 3.5], 1.0),
        ] {
            let scaling = toy_long_rope(context);
            let expected: Vec<f64> = (0..dim / 2)
                .map(|i| base.powf(-((2 * i) as f64) / dim as f64) / factors[i])
                .collect();
            let got: Vec<f32> = tensor_to_vec_as(&scaling.inverse_frequencies(base, dim, &device));
            assert_eq!(got.len(), dim / 2);
            for (got, expected) in got.iter().zip(&expected) {
                assert_scalar_close(f64::from(*got), *expected, 1e-6 * expected);
            }

            let rotary: RotaryEmbedding = RotaryEmbeddingConfig::new(len, dim)
                .with_scaling(scaling)
                .init(&device);
            let cos: Vec<f32> = tensor_to_vec_as(&rotary.cos);
            let sin: Vec<f32> = tensor_to_vec_as(&rotary.sin);
            for p in 0..len {
                for (i, f) in expected.iter().enumerate() {
                    let angle = p as f64 * f;
                    // f32 angles: a few ulps of the angle.
                    let tolerance = 1e-6 + 4e-7 * angle;
                    let at = p * dim / 2 + i;
                    assert_scalar_close(f64::from(cos[at]), magnitude * angle.cos(), tolerance);
                    assert_scalar_close(f64::from(sin[at]), magnitude * angle.sin(), tolerance);
                }
            }
        }
    }

    /// `LongRoPE`'s tables are caramel.py's `RotaryTable`'s, from
    /// `testdata/voxcpm/rope.safetensors`: the toy (the long list, at its
    /// magnitude of about 1.095), its short list (magnitude 1), and a head of
    /// 128 at a release-shaped factor curve, out to position 8191. The
    /// reference's tables are `[n, D]` in the halves layout, each half the
    /// same; each case's parameters are its metadata.
    #[cfg(feature = "store")]
    #[test]
    #[serial]
    fn test_long_rope_matches_the_reference() {
        use std::fs;

        use safetensors::SafeTensors;

        use crate::support::testing::{
            ToyFixture,
            testdata,
        };

        let device = cpu_device();
        let path = testdata!("voxcpm/rope.safetensors");
        let bytes = fs::read(&path).unwrap();
        let (_, header) = SafeTensors::read_metadata(&bytes).unwrap();
        let metadata = header.metadata().clone().unwrap();
        let fixture = ToyFixture::load_io(&path, &device);
        for case in ["toy", "short", "wide"] {
            let meta: serde_json::Value = serde_json::from_str(&metadata[case]).unwrap();
            let n = |key: &str| meta[key].as_u64().unwrap() as usize;
            let factors = |key: &str| -> Vec<f64> {
                meta[key]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .collect()
            };
            let (head_dim, len) = (n("head_dim"), n("cache_len"));
            let scaling = RopeScaling::long_rope(
                factors("short_factor"),
                factors("long_factor"),
                n("orig_max_pos"),
                n("max_pos"),
            );
            let magnitude = scaling.attention_factor();
            let rotary: RotaryEmbedding = RotaryEmbeddingConfig::new(len, head_dim)
                .with_base(meta["theta"].as_f64().unwrap())
                .with_scaling(scaling)
                .init(&device);
            let half = head_dim / 2;
            let positions = fixture.usizes(&format!("{case}.positions"));
            for (table, name) in [(&rotary.cos, "cos"), (&rotary.sin, "sin")] {
                let got: Vec<f32> = tensor_to_vec_as(table);
                let expected: Vec<f32> =
                    tensor_to_vec_as(&fixture.io::<2>(&format!("{case}.{name}")));
                for (row, &p) in positions.iter().enumerate() {
                    let expected = &expected[row * head_dim..(row + 1) * head_dim];
                    assert_eq!(expected[..half], expected[half..], "{case}.{name}: halves");
                    // Both sides' angles are f32, rounded apart: within
                    // about two ulps of the top frequency's angle, `p`.
                    let tolerance = 1e-6 + 1.5e-7 * p as f64;
                    for i in 0..half {
                        let (g, e) = (f64::from(got[p * half + i]), f64::from(expected[i]));
                        assert_scalar_close(g, e, tolerance);
                    }
                }
                assert!(
                    expected.iter().any(|v| f64::from(v.abs()) > 1.0) == (magnitude > 1.0),
                    "{case}: the magnitude"
                );
            }
        }
    }

    /// A `LongRoPE` list that is not one factor per frequency pair is
    /// refused at init, naming the list; an unrotated table uses none.
    #[test]
    #[serial]
    fn test_long_rope_factor_lengths() {
        let device = cpu_device();
        for (short, long, field) in [
            (vec![1.0; 3], vec![1.0; 4], "scaling.short_factor"),
            (vec![1.0; 4], vec![1.0; 5], "scaling.long_factor"),
        ] {
            let built: BunsenResult<RotaryEmbedding> = RotaryEmbeddingConfig::new(4, 8)
                .with_scaling(RopeScaling::long_rope(short, long, 1024, 4096))
                .try_init(&device);
            ErrorMatcher::constraint()
                .display(text::contains(format!("RotaryEmbeddingConfig.{field}")))
                .assert_err(&built);
        }
        let partial: BunsenResult<RotaryEmbedding> = RotaryEmbeddingConfig::new(4, 16)
            .with_rotary_dim(Some(8))
            .with_scaling(toy_long_rope(4096))
            .try_init(&device);
        assert!(partial.is_ok(), "the lists are over the rotated dimensions");
        let unrotated: BunsenResult<RotaryEmbedding> = RotaryEmbeddingConfig::new(4, 8)
            .with_rotary_dim(Some(0))
            .with_scaling(toy_long_rope(4096))
            .try_init(&device);
        assert!(unrotated.is_ok());
    }

    /// Tables kept in bf16 hold the exact f32 tables' values rounded to bf16:
    /// within bf16's half-ulp, kept in bf16 where the device has it (else in
    /// f32). `apply` casts them to its input's dtype, so an f32 input gives an
    /// f32 output.
    #[test]
    #[serial]
    fn test_tables_rounded_to_bf16() {
        let (device, _memory) = guarded_performance_device();

        let exact: RotaryEmbedding = RotaryEmbeddingConfig::new(64, 16).init(&device);
        let rounded: RotaryEmbedding = RotaryEmbeddingConfig::new(64, 16)
            .with_table_dtype(Some(FloatDType::BF16))
            .init(&device);
        let has_bf16 = device.supports_dtype(DType::BF16);
        assert_eq!(exact.cos.dtype(), DType::F32);
        assert_eq!(
            rounded.cos.dtype(),
            if has_bf16 { DType::BF16 } else { DType::F32 },
            "kept in bf16 where the device has it"
        );
        let x: Tensor<4> = Tensor::ones([1, 64, 2, 16], &device);
        assert_eq!(rounded.apply(x.clone()).dtype(), DType::F32);
        if has_bf16 {
            assert_eq!(rounded.apply(x.cast(DType::BF16)).dtype(), DType::BF16);
        }
        for (e, r) in [(exact.cos, rounded.cos), (exact.sin, rounded.sin)] {
            let e = tensor_to_vec_as::<f32, _>(&e);
            let r = tensor_to_vec_as::<f32, _>(&r.cast(DType::F32));
            assert!(e != r, "rounding changed nothing");
            for (e, r) in e.iter().zip(&r) {
                assert_eq!(bf16::from_f32(*r).to_f32(), *r, "{r} is not a bf16 value");
                assert_scalar_close(*e, *r, e.abs() * 2f32.powi(-8) + 1e-30);
            }
        }
    }

    /// A widened rotation of a bf16 input is the f32 rotation of it, rounded
    /// once; the passed-through dimensions are the input's, the clipped
    /// embedding widens as the whole one does, and an unwidened rotation runs
    /// in bf16.
    #[test]
    #[serial]
    fn test_widening() {
        let device = cpu_device();
        let (seq_len, head_dim, rotary_dim) = (32, 12, 8);
        let config = RotaryEmbeddingConfig::new(seq_len, head_dim)
            .with_rotary_dim(Some(rotary_dim))
            .with_pair_layout(RotaryPairLayout::Interleaved);
        assert_eq!(config.widening, Widening::NONE, "unwidened by default");
        let plain: RotaryEmbedding = config.init(&device);
        let wide: RotaryEmbedding = config.with_widening(Widening::F32).init(&device);
        assert_eq!(wide.clip_range(1..3).widening, Widening::F32);

        let x = seeded_tensor::<4>(4, [2, seq_len, 3, head_dim], Distribution::Default, &device)
            .cast(DType::BF16);
        let got = wide.apply(x.clone());
        assert_eq!(got.dtype(), DType::BF16);
        let expected = plain.apply(x.clone().cast(DType::F32)).cast(DType::BF16);
        got.clone()
            .into_data()
            .assert_eq(&expected.into_data(), true);
        got.clone()
            .slice_dim(3, rotary_dim..)
            .into_data()
            .assert_eq(&x.clone().slice_dim(3, rotary_dim..).into_data(), true);

        let unwidened = plain.apply(x);
        assert_eq!(unwidened.dtype(), DType::BF16);
        assert!(
            unwidened
                .cast(DType::F32)
                .not_equal(got.cast(DType::F32))
                .any()
                .into_scalar::<bool>(),
            "the bf16 rotation rounds where the f32 one does not"
        );
    }

    /// `clip_range` keeps exactly the tables' rows of the range.
    #[test]
    #[serial]
    fn test_clip_range() {
        let (device, _memory) = guarded_performance_device();

        let config = RotaryEmbeddingConfig::new(1024, 64);
        let re: RotaryEmbedding = config.init(&device);
        assert_eq!(re.seq_len(), 1024);
        assert_eq!(re.head_dim(), 64);

        let clip_re = re.clip_range(10..20);
        assert_eq!(clip_re.seq_len(), 10);
        clip_re
            .sin
            .clone()
            .to_data()
            .assert_eq(&re.sin.clone().slice_dim(1, 10..20).to_data(), true);
        clip_re
            .cos
            .clone()
            .to_data()
            .assert_eq(&re.cos.clone().slice_dim(1, 10..20).to_data(), true);
    }

    /// A base that is not positive and finite is refused, naming the field.
    #[test]
    #[serial]
    fn test_base_must_be_positive_and_finite() {
        let device = cpu_device();
        for base in [0.0, -10.0, f64::NAN, f64::INFINITY] {
            let built: BunsenResult<RotaryEmbedding> = RotaryEmbeddingConfig::new(8, 4)
                .with_base(base)
                .try_init(&device);
            ErrorMatcher::constraint()
                .display(text::contains("RotaryEmbeddingConfig.base"))
                .assert_err(&built);
        }
    }

    /// A fractional base is used as it is, not truncated: its tables are
    /// not the whole base's.
    #[test]
    #[serial]
    fn test_a_fractional_base_is_kept() {
        let device = cpu_device();
        let tables = |base: f64| {
            let rotary: RotaryEmbedding = RotaryEmbeddingConfig::new(8, 4)
                .with_base(base)
                .init(&device);
            tensor_to_vec_as::<f32, _>(&rotary.cos)
        };
        assert_ne!(tables(10.5), tables(10.0));
    }

    /// The config's meta (base 10000 by default) is the embedding's, and
    /// `apply` rotates each head's halves by the tables: `[x1 cos + x2 sin, -x1
    /// sin + x2 cos]`, keeping the input's shape.
    #[test]
    #[serial]
    fn test_rotary_embedding() {
        let (device, _memory) = guarded_performance_device();

        let batch = 1;
        let heads = 2;
        let seq_len = 1024;
        let head_dim = 64;

        let config = RotaryEmbeddingConfig::new(seq_len, head_dim);
        assert_eq!(config.seq_len(), seq_len);
        assert_eq!(config.head_dim(), head_dim);
        assert_eq!(config.base, 10000.0);

        let re: RotaryEmbedding = config.init(&device);
        assert_eq!(re.seq_len(), seq_len);
        assert_eq!(re.head_dim(), head_dim);

        let input: Tensor<4> = seeded_tensor(
            101,
            [batch, seq_len, heads, head_dim],
            Distribution::Default,
            &device,
        );

        let output = re.apply(input.clone());
        assert_shape_contract!(
            ["B", "T", "H", "D"],
            &output.dims(),
            &[("B", batch), ("T", seq_len), ("H", heads), ("D", head_dim)]
        );

        let x1 = input.clone().slice_dim(3, s![..head_dim / 2]);
        let x2 = input.clone().slice_dim(3, s![head_dim / 2..]);
        let y1 = x1.clone() * re.cos.clone() + x2.clone() * re.sin.clone();
        let y2 = x1 * (-re.sin.clone()) + x2 * re.cos.clone();
        let expected = Tensor::cat(vec![y1, y2], 3);

        expected
            .to_data()
            .assert_approx_eq(&output.to_data(), Tolerance::<f32>::default());
    }

    /// A partial rotary rotates the leading `rotary_dim` head dimensions as a
    /// full rotary of that width would, frequencies and all, and passes the
    /// rest through unchanged.
    #[test]
    #[serial]
    fn test_partial_rotary() {
        let device = cpu_device();
        let (seq_len, head_dim, rotary_dim) = (6, 12, 4);
        for direction in [RotaryDirection::Forward, RotaryDirection::Reverse] {
            let cfg = RotaryEmbeddingConfig::new(seq_len, head_dim)
                .with_rotary_dim(Some(rotary_dim))
                .with_direction(direction);
            assert_eq!(cfg.rotary_dim(), rotary_dim);
            let partial: RotaryEmbedding = cfg.init(&device);
            assert_eq!(partial.head_dim(), head_dim);
            assert_eq!(partial.rotary_dim(), rotary_dim);
            assert_eq!(partial.clip_range(1..3).rotary_dim(), rotary_dim);
            let full: RotaryEmbedding = RotaryEmbeddingConfig::new(seq_len, rotary_dim)
                .with_direction(direction)
                .init(&device);

            let x =
                seeded_tensor::<4>(2, [2, seq_len, 3, head_dim], Distribution::Default, &device);
            let y = partial.apply(x.clone());
            assert_eq!(y.dims(), [2, seq_len, 3, head_dim]);
            y.clone()
                .slice_dim(3, s![..rotary_dim])
                .into_data()
                .assert_approx_eq::<f32>(
                    &full
                        .apply(x.clone().slice_dim(3, s![..rotary_dim]))
                        .into_data(),
                    Tolerance::default(),
                );
            assert_eq!(
                y.slice_dim(3, s![rotary_dim..]).into_data(),
                x.slice_dim(3, s![rotary_dim..]).into_data(),
                "the rest passes through"
            );
        }

        let unset = RotaryEmbeddingConfig::new(2, 8);
        assert_eq!(unset.rotary_dim(), 8, "all of head_dim by default");
        for (bad, why) in [(3, "3 is not a multiple of 2"), (10, "10 is outside 0..=8")] {
            ErrorMatcher::constraint()
                .constraint_on("RotaryEmbeddingConfig", "rotary_dim")
                .message_contains(why)
                .assert_err(
                    &RotaryEmbeddingConfig::new(2, 8)
                        .with_rotary_dim(Some(bad))
                        .try_init(&device),
                );
        }
    }

    /// An unrotated rotary rotates nothing: its tables are empty, sliced as
    /// any other's, and its rotation is the identity, in any dtype.
    #[test]
    #[serial]
    fn test_unrotated_is_the_identity() {
        let (device, _memory) = guarded_performance_device();
        let mut config = RotaryEmbeddingConfig::unrotated(8);
        config.seq_len = 6;
        let rope: RotaryEmbedding = config.init(&device);
        assert_eq!(
            (rope.seq_len(), rope.head_dim(), rope.rotary_dim()),
            (6, 8, 0)
        );
        let rope = rope.clip_range(2..5);
        assert_eq!(rope.seq_len(), 3);
        let x: Tensor<4> = seeded_tensor(102, [2, 3, 4, 8], Distribution::Default, &device);
        assert_eq!(rope.apply(x.clone()).into_data(), x.into_data());
    }

    /// At position 1 the first pair turns one radian. Under `Halves` its
    /// coordinates are dimensions 0 and 2 of a 4-wide head, under
    /// `Interleaved` dimensions 0 and 1; `Forward` turns `(1, 0)` to
    /// `(cos 1, sin 1)`.
    #[test]
    #[serial]
    fn test_pair_layouts() {
        let device = cpu_device();
        assert_eq!(
            RotaryEmbeddingConfig::new(1, 2).pair_layout,
            RotaryPairLayout::Halves,
            "halves by default"
        );
        let x = Tensor::<4>::from_data(
            [[[[0.0f32, 0.0, 0.0, 0.0]]], [[[1.0, 0.0, 0.0, 0.0]]]],
            &device,
        )
        .reshape([1, 2, 1, 4]);
        let (c, s) = (1f32.cos(), 1f32.sin());
        for (layout, expected) in [
            (RotaryPairLayout::Halves, [c, 0.0, s, 0.0]),
            (RotaryPairLayout::Interleaved, [c, s, 0.0, 0.0]),
        ] {
            let re: RotaryEmbedding = RotaryEmbeddingConfig::new(2, 4)
                .with_direction(RotaryDirection::Forward)
                .with_pair_layout(layout)
                .init(&device);
            let y: Vec<f32> = tensor_to_vec_as::<f32, _>(&re.apply(x.clone()).slice_dim(1, 1..2));
            for (y, e) in y.iter().zip(expected) {
                assert!((y - e).abs() < 1e-6, "{layout:?}: {y:?} vs {expected:?}");
            }
        }
    }

    /// `Interleaved` is `Halves` on a head whose rotated span is permuted
    /// from adjacent pairs to halves (`[0, 2, 4, …, 1, 3, 5, …]`), and back:
    /// in both directions, and with a partial rotary, whose unrotated tail
    /// passes through.
    #[test]
    #[serial]
    fn test_interleaved_is_permuted_halves() {
        let device = cpu_device();
        let (seq_len, head_dim, rotary_dim) = (5, 12, 8);
        let to_halves: Vec<i64> = (0..rotary_dim as i64)
            .step_by(2)
            .chain((1..rotary_dim as i64).step_by(2))
            .chain(rotary_dim as i64..head_dim as i64)
            .collect();
        let mut from_halves = vec![0i64; head_dim];
        for (j, &i) in to_halves.iter().enumerate() {
            from_halves[i as usize] = j as i64;
        }
        let index = |v: &[i64]| Tensor::<1, burn::tensor::Int>::from_data(v, &device);

        let x = seeded_tensor::<4>(3, [2, seq_len, 3, head_dim], Distribution::Default, &device);
        for direction in [RotaryDirection::Forward, RotaryDirection::Reverse] {
            let config = RotaryEmbeddingConfig::new(seq_len, head_dim)
                .with_rotary_dim(Some(rotary_dim))
                .with_direction(direction);
            let halves: RotaryEmbedding = config.clone().init(&device);
            let interleaved: RotaryEmbedding = config
                .with_pair_layout(RotaryPairLayout::Interleaved)
                .init(&device);

            let expected = halves
                .apply(x.clone().select(3, index(&to_halves)))
                .select(3, index(&from_halves));
            interleaved
                .apply(x.clone())
                .into_data()
                .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::default());
            assert_eq!(
                interleaved.clip_range(1..3).pair_layout,
                RotaryPairLayout::Interleaved
            );
        }
    }

    /// At position 1 the first frequency is one radian: `Forward` turns
    /// `(1, 0)` to `(cos 1, sin 1)`, `Reverse` to `(cos 1, -sin 1)`.
    #[test]
    #[serial]
    fn test_directions() {
        use crate::support::testing::cpu_device;
        let device = cpu_device();
        let x = Tensor::<4>::from_data([[[[0.0f32, 0.0]]], [[[1.0, 0.0]]]], &device)
            .reshape([1, 2, 1, 2]);
        for (direction, sign) in [
            (RotaryDirection::Forward, 1.0f32),
            (RotaryDirection::Reverse, -1.0),
        ] {
            let re: RotaryEmbedding = RotaryEmbeddingConfig::new(2, 2)
                .with_direction(direction)
                .init(&device);
            let y: Vec<f32> = tensor_to_vec_as::<f32, _>(&re.apply(x.clone()));
            assert!((y[2] - 1f32.cos()).abs() < 1e-6, "{direction:?}: {y:?}");
            assert!(
                (y[3] - sign * 1f32.sin()).abs() < 1e-6,
                "{direction:?}: {y:?}"
            );
        }
    }

    /// A clip outside the positions a table covers panics.
    #[test]
    #[serial]
    #[should_panic(expected = "outside the table's")]
    fn test_clip_outside_positions() {
        let device = cpu_device();
        let table: RotaryEmbedding = RotaryEmbeddingConfig::new(4, 8)
            .with_start(10)
            .init(&device);
        assert_eq!(table.positions(), 10..14);
        let _ = table.clip_range(9..12);
    }
}
