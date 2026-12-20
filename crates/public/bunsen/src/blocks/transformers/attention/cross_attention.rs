//! # Cross Attention
//!
//! A decoder's attention onto a source sequence that is not its own (an
//! image's tokens, an encoder's output): [`CrossAttention`], the
//! [`Cross`](crate::blocks::transformers::mixers::TokenMixer::Cross) token
//! mixer.
//!
//! ## Discussion
//!
//! Mllama's (Llama 3.2 Vision's) cross-attention layers attend to the image
//! tokens with grouped-query heads, per-head RMS norms on the queries and
//! keys, and no rotary embedding; a text token sees only the tiles of the
//! images before it, and one that sees none attends to every image token
//! ([`BlindQuery::AllKeys`]) and takes no feed-forward update
//! ([`CrossAttentionConfig::blind_feed_forward`] false; `transformers`'
//! `full_text_row_masked_out_mask`).

use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::{
        Linear,
        LinearConfig,
        norm::RmsNormConfig,
    },
    prelude::Bool,
    tensor::{
        Device,
        FloatDType,
    },
};

use crate::{
    blocks::norm::{
        BunsenNormalization,
        BunsenNormalizationConfig,
    },
    burner::{
        module::ModuleInit,
        tensor::Widening,
    },
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        WithOkOrPanic,
    },
    ops::transformers::attention::{
        KVCache,
        ScaledDotProductAttentionOptions,
        scaled_dot_product_attention,
    },
};

/// What a [`CrossAttention`] query that sees no source token attends to.
///
/// ## Discussion
///
/// [`AllKeys`](Self::AllKeys) is `transformers`' Mllama, whose mask zeroes a
/// fully masked row's bias.
#[derive(Config, Copy, Debug, PartialEq, Eq)]
pub enum BlindQuery {
    /// Nothing: its output is zero.
    Silent,

    /// Every source token, as if it saw them all: a fully masked row's bias
    /// is zeroed.
    AllKeys,
}

/// What a [`CrossAttention`] takes beside its input: the source it attends
/// to, and which source tokens each query sees.
#[derive(Clone, Debug, Default)]
pub struct CrossSides {
    /// The `[B_s, S, D]` source sequence, its width the attention's
    /// `d_model`; `B_s` divides the input's batch, each source row shared by
    /// `B / B_s` input rows. `None` reads the source's keys and values from
    /// the KV cache, where an earlier call left them.
    pub states: Option<Tensor<3>>,

    /// `[B, T, S]`, true at the source tokens each query sees; `None`, every
    /// query sees every source token.
    pub visible: Option<Tensor<3, Bool>>,
}

impl CrossSides {
    /// Whether it carries nothing.
    pub fn is_empty(&self) -> bool {
        self.states.is_none() && self.visible.is_none()
    }

    /// `[B, T, 1]`, true at the queries that see at least one source token;
    /// `None` without a visibility mask (every query sees them all).
    pub fn seen_rows(&self) -> Option<Tensor<3, Bool>> {
        self.visible.as_ref().map(|v| v.clone().any_dim(2))
    }
}

/// [`CrossAttention`] Meta: its heads and widths.
///
/// Implemented by [`CrossAttentionConfig`] and [`CrossAttention`].
pub trait CrossAttentionMeta {
    /// The number of query heads.
    fn n_heads(&self) -> usize;

    /// The number of key/value heads.
    fn n_kv_heads(&self) -> usize;

    /// The width of each head.
    fn head_dim(&self) -> usize;

    /// The width of the input, the source and the output.
    fn d_model(&self) -> usize;
}

/// Config for [`CrossAttention`].
///
/// Implements [`CrossAttentionMeta`].
#[derive(Config, Debug)]
pub struct CrossAttentionConfig {
    /// Number of query heads.
    pub n_heads: usize,

    /// Number of key/value heads.
    pub n_kv_heads: usize,

    /// The width of the input, the source and the output.
    pub d_model: usize,

    /// The width of each head; `None` is `d_model / n_heads`.
    #[config(default = "None")]
    pub head_dim: Option<usize>,

    /// The per-head query/key normalization, sized to `head_dim` whatever
    /// feature count it names; `None` normalizes nothing.
    #[config(default = "Some(BunsenNormalizationConfig::Rms(RmsNormConfig::new(0)))")]
    pub norm: Option<BunsenNormalizationConfig>,

    /// What a query that sees no source token attends to.
    #[config(default = "BlindQuery::Silent")]
    pub blind_query: BlindQuery,

    /// Whether a query that sees no source token takes its decoder block's
    /// feed-forward update; `false`, the update is zeroed, and the query
    /// leaves the feed-forward sublayer as it entered.
    #[config(default = false)]
    pub blind_feed_forward: bool,

    /// The widening the softmax runs in
    /// ([`ScaledDotProductAttentionOptions::softmax_widening`]).
    #[config(default = "Widening::NONE")]
    pub softmax_widening: Widening,
}

impl CrossAttentionMeta for CrossAttentionConfig {
    fn n_heads(&self) -> usize {
        self.n_heads
    }

    fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    /// Its `head_dim`, else `d_model / n_heads` (0 with no heads).
    fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or_else(|| self.d_model.checked_div(self.n_heads).unwrap_or(0))
    }

    fn d_model(&self) -> usize {
        self.d_model
    }
}

impl CrossAttentionConfig {
    /// The attention at `cross_index`, its slot among a [`KVCache`]'s
    /// cross-attention keys and values.
    ///
    /// # Errors
    /// As a norm's `try_init`.
    pub fn try_init(
        &self,
        cross_index: usize,
        device: &Device,
    ) -> BunsenResult<CrossAttention> {
        let head_dim = self.head_dim();
        let norm = || {
            self.norm
                .clone()
                .map(|n| n.with_num_features(head_dim).try_init(device))
                .transpose()
        };
        let linear = |d_in, d_out| LinearConfig::new(d_in, d_out).with_bias(false).init(device);
        Ok(CrossAttention {
            cross_index,
            n_heads: self.n_heads,
            n_kv_heads: self.n_kv_heads,
            head_dim,
            blind_query: self.blind_query,
            blind_feed_forward: self.blind_feed_forward,
            softmax_widening: self.softmax_widening,
            c_q: linear(self.d_model, self.n_heads * head_dim),
            q_norm: norm()?,
            c_k: linear(self.d_model, self.n_kv_heads * head_dim),
            k_norm: norm()?,
            c_v: linear(self.d_model, self.n_kv_heads * head_dim),
            c_proj: linear(self.n_heads * head_dim, self.d_model),
        })
    }

    /// [`try_init`](Self::try_init), panicking with its error's report.
    ///
    /// # Panics
    ///
    /// When `try_init` fails.
    pub fn init(
        &self,
        cross_index: usize,
        device: &Device,
    ) -> CrossAttention {
        self.try_init(cross_index, device).ok_or_panic()
    }
}

/// Grouped-query attention from an input sequence onto a source sequence,
/// with no rotary embedding and no causal mask: each query sees the source
/// tokens its [`CrossSides::visible`] mask allows.
///
/// Its source's keys and values are projected from the source states when a
/// call is given them, and kept in a [`KVCache`]'s cross-attention slot
/// [`cross_index`](Self::cross_index) when a cache is given, so a decode
/// projects them once.
///
/// Built by [`CrossAttentionConfig`].
/// Implements [`CrossAttentionMeta`].
#[derive(Module, Debug)]
pub struct CrossAttention {
    /// Its slot among a [`KVCache`]'s cross-attention keys and values.
    pub cross_index: usize,

    /// Number of query heads.
    pub n_heads: usize,

    /// Number of key/value heads.
    pub n_kv_heads: usize,

    /// The width of each head.
    pub head_dim: usize,

    /// What a query that sees no source token attends to.
    #[module(skip)]
    pub blind_query: BlindQuery,

    /// Whether a query that sees no source token takes its decoder block's
    /// feed-forward update.
    #[module(skip)]
    pub blind_feed_forward: bool,

    /// The widening the softmax runs in.
    #[module(skip)]
    pub softmax_widening: Widening,

    /// Query projection, `[D, H d]`.
    pub c_q: Linear,

    /// Query normalization, per head; `None` without one.
    pub q_norm: Option<BunsenNormalization>,

    /// Key projection, `[D, H_kv d]`.
    pub c_k: Linear,

    /// Key normalization, per head; `None` without one.
    pub k_norm: Option<BunsenNormalization>,

    /// Value projection, `[D, H_kv d]`.
    pub c_v: Linear,

    /// Output projection, `[H d, D]`.
    pub c_proj: Linear,
}

impl crate::burner::module::InputDTypes for CrossAttention {
    /// Its projections' dtype.
    fn preferred_dtype(&self) -> FloatDType {
        FloatDType::from(self.c_q.weight.val().dtype())
    }
}

impl crate::burner::module::ResultDType for CrossAttention {
    /// Its own: the output projection's.
    fn result_dtype(
        &self,
        _input: FloatDType,
    ) -> FloatDType {
        crate::burner::module::InputDTypes::preferred_dtype(self)
    }
}

impl CrossAttentionMeta for CrossAttention {
    fn n_heads(&self) -> usize {
        self.n_heads
    }

    fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    fn head_dim(&self) -> usize {
        self.head_dim
    }

    fn d_model(&self) -> usize {
        self.c_q.weight.dims()[0]
    }
}

impl CrossAttention {
    /// `x`, `[B, T, heads * head_dim]`, as `[B, heads, T, head_dim]`, each
    /// head through `norm` when there is one.
    fn heads(
        &self,
        x: Tensor<3>,
        heads: usize,
        norm: Option<&BunsenNormalization>,
    ) -> Tensor<4> {
        let [b, t] = unpack_shape_contract!(["B", "T", "HD"], &x.dims(), &["B", "T"]);
        let x = x.reshape([b, t, heads, self.head_dim]);
        match norm {
            Some(norm) => norm.forward(x),
            None => x,
        }
        .swap_dims(1, 2)
    }

    /// The source's keys and values, `[B_s, H_kv, S, head_dim]` each: the
    /// keys normalized per head.
    pub fn keys_values(
        &self,
        states: Tensor<3>,
    ) -> (Tensor<4>, Tensor<4>) {
        let _ = unpack_shape_contract!(
            ["B_s", "S", "D"],
            &states.dims(),
            &["B_s", "S"],
            &[("D", self.d_model())]
        );
        let k = self.heads(
            self.c_k.forward(states.clone()),
            self.n_kv_heads,
            self.k_norm.as_ref(),
        );
        let v = self.heads(self.c_v.forward(states), self.n_kv_heads, None);
        (k, v)
    }

    /// Whether a forward has a source to attend: states in `sides`, or keys
    /// and values in the cache's slot.
    pub fn has_source(
        &self,
        kv_cache: &Option<&mut KVCache>,
        sides: &CrossSides,
    ) -> bool {
        sides.states.is_some()
            || kv_cache
                .as_ref()
                .is_some_and(|c| c.cross_kv(self.cross_index).is_some())
    }

    /// Forward Pass.
    ///
    /// # Arguments
    /// - `input`: a `[B, T, D]` sequence.
    /// - `kv_cache`: optional KV cache: given `sides`' states, their keys and
    ///   values are kept in its slot; without them, read from it.
    /// - `sides`: the source states, and the source tokens each query sees.
    ///
    /// # Returns
    /// - `[B, T, D]` attention.
    ///
    /// # Panics
    /// If there is no source ([`has_source`](Self::has_source)), or a source
    /// row count does not divide the input's batch.
    pub fn forward(
        &self,
        input: Tensor<3>,
        kv_cache: &mut Option<&mut KVCache>,
        sides: CrossSides,
    ) -> Tensor<3> {
        let [b, t] = unpack_shape_contract!(
            ["B", "T", "D"],
            &input.dims(),
            &["B", "T"],
            &[("D", self.d_model())]
        );
        #[cfg(any(debug_assertions, test))]
        crate::burner::module::assert_input_dtype(self, input.dtype(), "cross attention");
        let CrossSides { states, visible } = sides;
        let (k, v) = match (states, kv_cache.as_deref_mut()) {
            (Some(states), cache) => {
                let (k, v) = self.keys_values(states);
                if let Some(cache) = cache {
                    cache.set_cross_kv(self.cross_index, k.clone(), v.clone());
                }
                (k, v)
            }
            (None, Some(cache)) => cache
                .cross_kv(self.cross_index)
                .expect("a cross attention with no source: no states, none cached"),
            (None, None) => panic!("a cross attention with no source: no states, no cache"),
        };
        // Each source row serves `group` input rows.
        let [rows, s] = unpack_shape_contract!(
            ["rows", "H_kv", "S", "d"],
            &k.dims(),
            &["rows", "S"],
            &[("H_kv", self.n_kv_heads), ("d", self.head_dim)]
        );
        let [group] =
            unpack_shape_contract!(["group" * "rows"], &[b], &["group"], &[("rows", rows)]);
        let shared = |x: Tensor<4>| match group {
            1 => x,
            g => x.unsqueeze_dim::<5>(1).repeat_dim(1, g).reshape([
                b,
                self.n_kv_heads,
                s,
                self.head_dim,
            ]),
        };
        let (k, v) = (shared(k), shared(v));
        let visible = visible.map(|visible| {
            #[cfg(any(debug_assertions, test))]
            crate::contracts::assert_shape_contract_periodically!(
                ["B", "T", "S"],
                &visible.dims(),
                &[("B", b), ("T", t), ("S", s)]
            );
            match self.blind_query {
                BlindQuery::Silent => visible,
                BlindQuery::AllKeys => {
                    let blind = visible.clone().any_dim(2).bool_not();
                    visible.bool_or(blind.expand([b, t, s]))
                }
            }
        });
        let q = self.heads(self.c_q.forward(input), self.n_heads, self.q_norm.as_ref());
        let options = ScaledDotProductAttentionOptions::new()
            .with_enable_gqa(self.n_heads != self.n_kv_heads)
            .with_softmax_widening(self.softmax_widening);
        let y = scaled_dot_product_attention(q, k, v, None, None, visible, options)
            .swap_dims(1, 2)
            .reshape([b, t, self.n_heads * self.head_dim]);
        let y = self.c_proj.forward(y);
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["B", "T", "D"],
            &y.dims(),
            &[("B", b), ("T", t), ("D", self.d_model())]
        );
        y
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{
        Distribution,
        Tolerance,
        activation::softmax,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        ops::transformers::attention::KVCacheConfig,
        support::testing::{
            assert_meta,
            assert_tensors_close,
            cpu_device,
            seeded_tensor,
        },
    };

    /// The config and the attention answer the meta alike; a head width
    /// left unset is `d_model / n_heads`.
    #[test]
    fn test_meta() {
        let config = CrossAttentionConfig::new(4, 2, 12).with_head_dim(Some(5));
        let attention = config.init(0, &cpu_device());
        assert_meta!([config, attention] => {
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 5,
            d_model: 12,
        });
        assert_eq!(CrossAttentionConfig::new(4, 2, 12).head_dim(), 3);
        assert_eq!(CrossAttentionConfig::new(0, 0, 12).head_dim(), 0);
    }

    /// Four query heads over two key/value heads of 4, over a 12-wide model.
    fn attention(blind_query: BlindQuery) -> CrossAttention {
        CrossAttentionConfig::new(4, 2, 12)
            .with_head_dim(Some(4))
            .with_blind_query(blind_query)
            .init(0, &cpu_device())
    }

    /// The attention by hand: each query head's softmax over its key/value
    /// head's keys, under a `[B, T, S]` 0/1 visibility (a hidden key's score
    /// pushed to `-inf`), the values they weigh, projected.
    fn by_hand(
        a: &CrossAttention,
        x: Tensor<3>,
        states: Tensor<3>,
        visible: Option<Tensor<3>>,
    ) -> Tensor<3> {
        let [b, t, _] = x.dims();
        let (k, v) = a.keys_values(states);
        let q = a.heads(a.c_q.forward(x), a.n_heads, a.q_norm.as_ref());
        let g = a.n_heads / a.n_kv_heads;
        let k = k.repeat_dim(1, g);
        let v = v.repeat_dim(1, g);
        // Query head h reads key head h / g: the repeat laid them out
        // [kv0, kv1, kv0, kv1]; regroup to [kv0, kv0, kv1, kv1].
        let order = |x: Tensor<4>| {
            let [b, _, s, d] = x.dims();
            x.reshape([b, g, a.n_kv_heads, s, d])
                .swap_dims(1, 2)
                .reshape([b, a.n_heads, s, d])
        };
        let (k, v) = (order(k), order(v));
        let scores = q.matmul(k.swap_dims(2, 3)) / (a.head_dim as f64).sqrt();
        let scores = match visible {
            Some(m) => scores + (m - 1.0).unsqueeze_dim::<4>(1) * 1e9,
            None => scores,
        };
        let y =
            softmax(scores, 3)
                .matmul(v)
                .swap_dims(1, 2)
                .reshape([b, t, a.n_heads * a.head_dim]);
        a.c_proj.forward(y)
    }

    /// The forward is the attention by hand, unmasked and masked.
    #[test]
    #[serial]
    fn test_cross_attention_forward() {
        let device = cpu_device();
        let a = attention(BlindQuery::Silent);
        let x: Tensor<3> = seeded_tensor(1, [2, 3, 12], Distribution::Default, &device);
        let states: Tensor<3> = seeded_tensor(2, [2, 5, 12], Distribution::Default, &device);
        let tol = Tolerance::default();
        let sides = |visible| CrossSides {
            states: Some(states.clone()),
            visible,
        };
        assert_tensors_close(
            &a.forward(x.clone(), &mut None, sides(None)),
            &by_hand(&a, x.clone(), states.clone(), None),
            tol,
        );
        let mask = Tensor::<3>::from_floats(
            [
                [
                    [1., 1., 0., 0., 0.],
                    [1., 1., 1., 0., 0.],
                    [1., 1., 1., 1., 1.],
                ],
                [
                    [0., 0., 0., 1., 1.],
                    [1., 0., 0., 0., 0.],
                    [0., 1., 1., 0., 0.],
                ],
            ],
            &device,
        );
        assert_tensors_close(
            &a.forward(x.clone(), &mut None, sides(Some(mask.clone().bool()))),
            &by_hand(&a, x, states, Some(mask)),
            tol,
        );
    }

    /// A query that sees no source token: silent, its attention is zero (the
    /// output projection has no bias); under `AllKeys`, it attends every
    /// token, as an unmasked query does.
    #[test]
    #[serial]
    fn test_blind_queries() {
        let device = cpu_device();
        let x: Tensor<3> = seeded_tensor(1, [1, 2, 12], Distribution::Default, &device);
        let states: Tensor<3> = seeded_tensor(2, [1, 4, 12], Distribution::Default, &device);
        let visible = Tensor::<3>::from_floats([[[1., 1., 0., 0.], [0., 0., 0., 0.]]], &device);
        let sides = || CrossSides {
            states: Some(states.clone()),
            visible: Some(visible.clone().bool()),
        };
        let seen = sides().seen_rows().unwrap();
        assert_eq!(
            seen.into_data().iter::<bool>().collect::<Vec<_>>(),
            [true, false]
        );
        let silent = attention(BlindQuery::Silent);
        let y = silent.forward(x.clone(), &mut None, sides());
        assert_eq!(y.slice([0..1, 1..2]).abs().max().into_scalar::<f32>(), 0.0);
        let mut all = attention(BlindQuery::AllKeys);
        all.c_q = silent.c_q.clone();
        all.c_k = silent.c_k.clone();
        all.c_v = silent.c_v.clone();
        all.c_proj = silent.c_proj.clone();
        let y = all.forward(x.clone(), &mut None, sides());
        let open = all.forward(
            x.clone(),
            &mut None,
            CrossSides {
                states: Some(states.clone()),
                visible: None,
            },
        );
        assert_tensors_close(
            &y.clone().slice([0..1, 1..2]),
            &open.slice([0..1, 1..2]),
            Tolerance::default(),
        );
        assert_tensors_close(
            &y.slice([0..1, 0..1]),
            &by_hand(&all, x, states, Some(visible)).slice([0..1, 0..1]),
            Tolerance::default(),
        );
    }

    /// Through a cache: the first call's states set the slot; a later call
    /// without states reads it, and matches a call given the states again; a
    /// source row serves a group of input rows.
    #[test]
    #[serial]
    fn test_cross_attention_through_the_cache() {
        let device = cpu_device();
        let a = CrossAttentionConfig::new(4, 2, 12)
            .with_head_dim(Some(4))
            .init(1, &device);
        let states: Tensor<3> = seeded_tensor(2, [1, 5, 12], Distribution::Default, &device);
        let x: Tensor<3> = seeded_tensor(1, [2, 3, 12], Distribution::Default, &device);
        let mut cache = KVCacheConfig::new(2, 2, 8, 4, 1)
            .with_cross_layers(Some(2))
            .init(&device);
        let with_states = CrossSides {
            states: Some(states.clone()),
            visible: None,
        };
        assert!(!a.has_source(&Some(&mut cache), &CrossSides::default()));
        let first = a.forward(x.clone(), &mut Some(&mut cache), with_states.clone());
        assert!(a.has_source(&Some(&mut cache), &CrossSides::default()));
        assert_eq!(cache.group(), 2);
        let again = a.forward(x.clone(), &mut Some(&mut cache), CrossSides::default());
        assert_tensors_close(&again, &first, Tolerance::default());
        let both = Tensor::cat(vec![states.clone(), states], 0);
        let uncached = a.forward(
            x,
            &mut None,
            CrossSides {
                states: Some(both),
                visible: None,
            },
        );
        assert_tensors_close(&first, &uncached, Tolerance::default());
    }

    /// No source, no forward.
    #[test]
    #[should_panic(expected = "no source")]
    fn test_no_source_panics() {
        let device = cpu_device();
        let a = attention(BlindQuery::Silent);
        let x: Tensor<3> = seeded_tensor(1, [1, 2, 12], Distribution::Default, &device);
        let _ = a.forward(x, &mut None, CrossSides::default());
    }
}
