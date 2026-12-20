//! `FrameSelfAttention`: self-attention over a clip's frames at each position.

use alloc::{
    format,
    vec::Vec,
};

use burn::{
    config::Config,
    module::Module,
    nn::{
        GroupNormConfig,
        Linear,
        LinearConfig,
    },
    prelude::Tensor,
    tensor::{
        Device,
        TensorCreationOptions,
    },
};

use crate::{
    blocks::{
        activation::BunsenActivationConfig,
        mlp::{
            BunsenGatedMlp,
            BunsenGatedMlpConfig,
            BunsenGatedMlpMeta,
        },
        norm::{
            BunsenLayerNormConfig,
            BunsenNormalization,
            BunsenNormalizationConfig,
            NormAxis,
        },
        transformers::{
            attention::csa::{
                AttentionMask,
                CausalSelfAttention,
                CausalSelfAttentionConfig,
                CausalSelfAttentionMeta,
            },
            embedding::{
                RotaryEmbedding,
                RotaryEmbeddingConfig,
            },
        },
    },
    burner::module::ModuleInit,
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
    ops::embedding::interleaved_sinusoid_table,
};

/// [`FrameSelfAttention`] Meta: its width, heads, window and depth.
///
/// Implemented by [`FrameSelfAttentionConfig`] and [`FrameSelfAttention`].
pub trait FrameSelfAttentionMeta {
    /// The map's channels: the attention's input, output and token width.
    fn channels(&self) -> usize;

    /// The heads.
    fn heads(&self) -> usize;

    /// The frames of one clip: the batch is `clips · frames` maps, clip by
    /// clip, and each clip's frames attend to each other.
    fn frames(&self) -> usize;

    /// The transformer layers.
    fn layers(&self) -> usize;

    /// The attention sublayers of each layer.
    fn attentions(&self) -> usize;

    /// The feed-forward's hidden width.
    fn d_ff(&self) -> usize;

    /// The position table's longest timescale: its frequencies run from 1
    /// down to about its inverse.
    fn position_max_timescale(&self) -> f64;

    /// Each head's width: `channels / heads`.
    fn head_dim(&self) -> usize {
        self.channels() / self.heads()
    }

    /// The position table each attention's normed input adds: `[frames,
    /// channels]`, a frame's sines and cosines side by side
    /// ([`interleaved_sinusoid_table`]), computed in f64 and built in
    /// `options`' dtype.
    fn position_table(
        &self,
        options: impl Into<TensorCreationOptions>,
    ) -> Tensor<2>
    where
        Self: Sized,
    {
        interleaved_sinusoid_table(
            self.frames(),
            self.channels(),
            self.position_max_timescale(),
            options,
        )
    }
}

/// [`FrameSelfAttention`] Config.
#[derive(Config, Debug)]
pub struct FrameSelfAttentionConfig {
    /// The map's channels; even (the position table pairs them).
    pub channels: usize,

    /// The heads; they divide `channels`.
    pub heads: usize,

    /// The frames of one clip: the batch is `clips · frames` maps, clip by
    /// clip.
    pub frames: usize,

    /// The transformer layers.
    #[config(default = 1)]
    pub layers: usize,

    /// The attention sublayers of each layer, each with its own norm.
    #[config(default = 2)]
    pub attentions: usize,

    /// The feed-forward's hidden width over `channels`.
    #[config(default = 4)]
    pub ff_ratio: usize,

    /// The norm of the input map, before its projection to tokens, sized to
    /// `channels` whatever features it names; a channels-first norm.
    #[config(default = "FrameSelfAttentionConfig::default_map_norm()")]
    pub map_norm: BunsenNormalizationConfig,

    /// The norm before each attention and the feed-forward, sized to
    /// `channels` whatever features it names; a last-axis (token) norm.
    #[config(default = "FrameSelfAttentionConfig::default_token_norm()")]
    pub token_norm: BunsenNormalizationConfig,

    /// The position table's longest timescale.
    #[config(default = 10000.0)]
    pub position_max_timescale: f64,
}

impl FrameSelfAttentionMeta for FrameSelfAttentionConfig {
    fn channels(&self) -> usize {
        self.channels
    }

    fn heads(&self) -> usize {
        self.heads
    }

    fn frames(&self) -> usize {
        self.frames
    }

    fn layers(&self) -> usize {
        self.layers
    }

    fn attentions(&self) -> usize {
        self.attentions
    }

    fn d_ff(&self) -> usize {
        self.ff_ratio * self.channels
    }

    fn position_max_timescale(&self) -> f64 {
        self.position_max_timescale
    }
}

impl FrameSelfAttentionConfig {
    /// [`map_norm`](Self::map_norm)'s default: a group norm of 32 groups,
    /// epsilon `1e-6`.
    pub fn default_map_norm() -> BunsenNormalizationConfig {
        GroupNormConfig::new(32, 0).with_epsilon(1e-6).into()
    }

    /// [`token_norm`](Self::token_norm)'s default: a layer norm, epsilon
    /// `1e-5`.
    pub fn default_token_norm() -> BunsenNormalizationConfig {
        BunsenLayerNormConfig::new(0).into()
    }

    /// Checks the config: an even width that its heads divide, a window, at
    /// least one layer of at least one attention, a feed-forward, a
    /// channels-first map norm and a last-axis token norm.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause naming the field.
    pub fn try_validate(&self) -> BunsenResult<()> {
        const OWNER: &str = "FrameSelfAttentionConfig";
        for (field, value) in [
            ("channels", self.channels),
            ("heads", self.heads),
            ("frames", self.frames),
            ("layers", self.layers),
            ("attentions", self.attentions),
            ("ff_ratio", self.ff_ratio),
        ] {
            if value == 0 {
                return Err(ConstraintError::zero_or_empty(OWNER, field).into());
            }
        }
        if !self.channels.is_multiple_of(2) {
            return Err(ConstraintError::new(
                OWNER,
                "channels",
                Rule::NotMultiple {
                    value: self.channels,
                    of: "2 (a sine and a cosine per frequency)".into(),
                },
            )
            .into());
        }
        if !self.channels.is_multiple_of(self.heads) {
            return Err(ConstraintError::new(
                OWNER,
                "channels",
                Rule::NotMultiple {
                    value: self.channels,
                    of: format!("heads ({})", self.heads),
                },
            )
            .into());
        }
        self.map_norm.check_channels_first(OWNER, "map_norm")?;
        if self.token_norm.axis() == Some(NormAxis::Channel) {
            return Err(ConstraintError::custom(
                OWNER,
                "token_norm",
                "a channel-axis norm on a clip's frame tokens normalizes over its frames; use a \
                 last-axis norm (Layer, Rms)",
            )
            .into());
        }
        Ok(())
    }

    /// One attention sublayer's attention: bidirectional over the frames,
    /// bias-free query, key and value projections, a biased output
    /// projection, no query/key norm.
    fn attention(&self) -> CausalSelfAttentionConfig {
        CausalSelfAttentionConfig::new(self.heads, self.heads, self.channels)
            .with_norm(None)
            .with_output_bias(true)
            .with_mask(AttentionMask::Bidirectional)
    }

    /// The token norm, sized to the channels.
    fn sized_token_norm(&self) -> BunsenNormalizationConfig {
        self.token_norm.clone().with_num_features(self.channels)
    }

    /// Layer `layer`: its attention sublayers, numbered on from
    /// `layer · attentions`, and its feed-forward.
    fn try_init_layer(
        &self,
        layer: usize,
        device: &Device,
    ) -> BunsenResult<FrameSelfAttentionLayer> {
        let mut norms = Vec::with_capacity(self.attentions);
        let mut attentions = Vec::with_capacity(self.attentions);
        for i in 0..self.attentions {
            norms.push(
                self.sized_token_norm()
                    .try_init(device)
                    .with_context(|| format!("norms.{i}"))?,
            );
            attentions.push(
                self.attention()
                    .try_init(layer * self.attentions + i, device)
                    .with_context(|| format!("attentions.{i}"))?,
            );
        }
        Ok(FrameSelfAttentionLayer {
            norms,
            attentions,
            ff_norm: self
                .sized_token_norm()
                .try_init(device)
                .context("ff_norm")?,
            ff: BunsenGatedMlpConfig::new(self.channels, self.d_ff())
                .with_bias(true)
                .with_act(BunsenActivationConfig::Gelu)
                .try_init(device)
                .context("ff")?,
        })
    }
}

impl ModuleInit<FrameSelfAttention> for FrameSelfAttentionConfig {
    /// Builds the norms, projections and layers.
    ///
    /// # Errors
    ///
    /// As [`try_validate`](FrameSelfAttentionConfig::try_validate), and as
    /// the norms' and attentions' `try_init` (a group norm whose groups do
    /// not divide the channels).
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<FrameSelfAttention> {
        self.try_validate()?;
        let c = self.channels;
        let linear = || LinearConfig::new(c, c).init(device);
        let layers = (0..self.layers)
            .map(|i| {
                self.try_init_layer(i, device)
                    .with_context(|| format!("layers.{i}"))
            })
            .collect::<BunsenResult<Vec<_>>>()?;
        Ok(FrameSelfAttention {
            norm: self
                .map_norm
                .clone()
                .with_num_features(c)
                .try_init(device)
                .context("norm")?,
            proj_in: linear(),
            layers,
            proj_out: linear(),
            frames: self.frames,
            position_max_timescale: self.position_max_timescale,
        })
    }
}

/// Multi-head self-attention over a clip's frames, at each position of its
/// maps: a temporal transformer over a batch of clips.
///
/// The input is a `[clips · frames, channels, height, width]` batch, each
/// clip's [`frames`](FrameSelfAttentionMeta::frames) maps in order, clip
/// after clip. Each position of a clip is a sequence of `frames` tokens of
/// `channels`, and attends over that sequence alone: clips, and positions,
/// never mix.
///
/// 1. `norm` normalizes each map (a group norm by default), and `proj_in`
///    projects each position's channels to a token.
/// 2. Each of the `layers`, on the tokens `x`:
///    1. for each attention sublayer, `x + attention(norm(x) + table)`, with
///       the [position table](FrameSelfAttentionMeta::position_table) added to
///       the normed tokens, frame by frame, and the attention bidirectional
///       over the frames;
///    2. then `x + ff(ff_norm(x))`, the feed-forward a gated `GELU` (exact, not
///       tanh-approximated) block.
/// 3. `proj_out` projects the tokens back to channels, as maps, and the input
///    is added.
///
/// Its output is the input's shape. Built by [`FrameSelfAttentionConfig`].
///
/// It also runs a frame at a time
/// ([`forward_streaming`](Self::forward_streaming)): one frame of each of a
/// batch of streams, its attentions over the cached normed inputs of earlier
/// frames ([`FrameSelfAttentionCache`]) and its own.
///
/// ## Discussion
///
/// This is `AnimateDiff`'s motion module
/// ([Guo et al. 2024][ref:guo2024animatediff]) as Video-Depth-Anything
/// ([Chen et al. 2025][ref:chen2025vda]) builds it: upstream's
/// `TemporalModule` with its absolute position encoding (`"ape"`) and its
/// `GEGLU` feed-forward, whose fused projection's halves are the gated
/// block's `up_proj` (the first) and `gate_proj` (the second). Upstream
/// registers its position table as a buffer of `temporal_max_len` rows; here
/// the window is `frames`, and the table is computed, not loaded. The
/// streaming forward is upstream's `cached_hidden_states` path
/// (`video_depth_stream.py`): each attention caches its normed input, before
/// the table, and the frame's query attends over the cached inputs and its
/// own, the table's first rows added to them all. Its
/// parameters keep upstream's structure: `norm`, `proj_in`, `layers` (its
/// `transformer_blocks`), each with `norms`, `attentions` (its
/// `attention_blocks`), `ff_norm` and `ff`, and `proj_out`.
///
/// ## Architecture
#[doc = architecture_doc!("frame_attention/summary")]
///
#[doc = architecture_doc!("frame_attention/across")]
///
#[doc = architecture_doc!("frame_attention/block")]
///
#[doc = architecture_doc!("frame_attention/clips")]
///
#[doc = architecture_doc!("frame_attention/keyframes")]
///
#[doc = architecture_doc!("frame_attention/stream")]
///
/// [mp:decoding_state/kv]: https://zspacelabs.ai/bunsen/book/modelopedia/l-cache.html#kv
/// [mp:depth_outputs/video]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html#video
/// [mp:mlp/glu]: https://zspacelabs.ai/bunsen/book/modelopedia/t-mlp.html#glu
/// [mp:pyramid_fusion/refine]: https://zspacelabs.ai/bunsen/book/modelopedia/d-pyramid.html#refine
/// [mp:self_attention/cost]: https://zspacelabs.ai/bunsen/book/modelopedia/t-attention.html#cost
/// [ref:chen2025vda]: https://arxiv.org/abs/2501.12375
/// [ref:guo2024animatediff]: https://arxiv.org/abs/2307.04725
/// [ref:vaswani2017]: https://arxiv.org/abs/1706.03762
#[doc = embed_doc_image::embed_image!("fig:frame_attention", "doc/architecture/fig/frame_attention.svg")]
#[doc = embed_doc_image::embed_image!("fig:frame_stream", "doc/architecture/fig/frame_stream.svg")]
#[derive(Module, Debug)]
pub struct FrameSelfAttention {
    /// The input map's norm.
    pub norm: BunsenNormalization,

    /// The channels to tokens.
    pub proj_in: Linear,

    /// The transformer layers.
    pub layers: Vec<FrameSelfAttentionLayer>,

    /// The tokens back to channels.
    pub proj_out: Linear,

    /// The frames of one clip.
    #[module(skip)]
    pub frames: usize,

    /// The position table's longest timescale.
    #[module(skip)]
    pub position_max_timescale: f64,
}

/// One layer of a [`FrameSelfAttention`]: its attention sublayers, each
/// `x + attention(norm(x) + table)`, then `x + ff(ff_norm(x))`.
///
/// Built by [`FrameSelfAttentionConfig`].
#[derive(Module, Debug)]
pub struct FrameSelfAttentionLayer {
    /// Each attention's norm.
    pub norms: Vec<BunsenNormalization>,

    /// The attentions, bidirectional over the frames.
    pub attentions: Vec<CausalSelfAttention>,

    /// The feed-forward's norm.
    pub ff_norm: BunsenNormalization,

    /// The gated feed-forward.
    pub ff: BunsenGatedMlp,
}

impl FrameSelfAttentionLayer {
    /// The layer on `[sequences, frames, channels]` tokens, `table` the
    /// `[1, frames, channels]` position table and `rotary` the attentions'
    /// (unrotated) rotary embedding.
    fn forward(
        &self,
        x: Tensor<3>,
        table: &Tensor<3>,
        rotary: &RotaryEmbedding,
    ) -> Tensor<3> {
        let x = self
            .norms
            .iter()
            .zip(&self.attentions)
            .fold(x, |x, (norm, attention)| {
                let z = norm.forward(x.clone()) + table.clone();
                x + attention.forward(z, rotary, &mut None)
            });
        x.clone() + self.ff.forward(self.ff_norm.forward(x))
    }

    /// The layer on one frame's `[sequences, 1, channels]` tokens after
    /// `history`'s frames: each attention sublayer's normed tokens joined
    /// after the history's at that sublayer (`history[f][first + i]`,
    /// `[sequences, 1, channels]` each), the `[1, history + 1, channels]`
    /// `table` added, the frame's token attending over them all. Each
    /// sublayer's normed tokens are pushed onto `cache`, in order.
    fn forward_streaming(
        &self,
        x: Tensor<3>,
        table: &Tensor<3>,
        rotary: &RotaryEmbedding,
        history: &[&[Tensor<3>]],
        first: usize,
        cache: &mut Vec<Tensor<3>>,
    ) -> Tensor<3> {
        let x = self.norms.iter().zip(&self.attentions).enumerate().fold(
            x,
            |x, (i, (norm, attention))| {
                let z = norm.forward(x.clone());
                let mut sequence: Vec<Tensor<3>> =
                    history.iter().map(|h| h[first + i].clone()).collect();
                sequence.push(z.clone());
                cache.push(z);
                let length = sequence.len();
                let z = Tensor::cat(sequence, 1) + table.clone();
                // Every token attends; the frame's, the last, is kept.
                x + attention
                    .forward(z, rotary, &mut None)
                    .narrow(1, length - 1, 1)
            },
        );
        x.clone() + self.ff.forward(self.ff_norm.forward(x))
    }
}

/// One frame's cache at a [`FrameSelfAttention`], for its streaming forward
/// ([`forward_streaming`](FrameSelfAttention::forward_streaming)): what
/// each attention sublayer's later frames attend to.
///
/// It is each attention sublayer's input for the frame, normed (the
/// sublayer's norm of its tokens, before the position table), layer by
/// layer: `[streams · positions, 1, channels]` each, a sequence per stream
/// and position of the frame's maps. The keys and values are not cached: the
/// position table a frame's tokens take moves as the history slides.
///
/// ## Architecture
#[doc = architecture_doc!("frame_attention/summary")]
///
/// See [Frame Attention][mp:frame_attention] for the rest: attention across
/// frames, the block, clips and windows, re-fed keyframes, and why a
/// streamed frame caches its normed inputs and not its keys and values.
///
/// [mp:frame_attention]: https://zspacelabs.ai/bunsen/book/modelopedia/d-frames.html
/// [ref:chen2025vda]: https://arxiv.org/abs/2501.12375
/// [ref:guo2024animatediff]: https://arxiv.org/abs/2307.04725
#[derive(Debug, Clone)]
pub struct FrameSelfAttentionCache {
    /// Each attention sublayer's normed input, `[streams · positions, 1,
    /// channels]`, the layers' sublayers in order.
    pub tokens: Vec<Tensor<3>>,
}

impl FrameSelfAttentionMeta for FrameSelfAttention {
    fn channels(&self) -> usize {
        self.proj_in.weight.dims()[1]
    }

    fn heads(&self) -> usize {
        self.layers[0].attentions[0].n_heads()
    }

    fn frames(&self) -> usize {
        self.frames
    }

    fn layers(&self) -> usize {
        self.layers.len()
    }

    fn attentions(&self) -> usize {
        self.layers[0].attentions.len()
    }

    fn d_ff(&self) -> usize {
        self.layers[0].ff.d_ff()
    }

    fn position_max_timescale(&self) -> f64 {
        self.position_max_timescale
    }
}

impl FrameSelfAttention {
    /// Applies the attention.
    ///
    /// # Arguments
    ///
    /// - `input`: `[clips · frames, channels, height, width]`, each clip's
    ///   frames in order.
    ///
    /// # Returns
    ///
    /// `[clips · frames, channels, height, width]`.
    ///
    /// # Panics
    ///
    /// When the batch is not a whole number of clips, or the channels are
    /// not the attention's.
    pub fn forward(
        &self,
        input: Tensor<4>,
    ) -> Tensor<4> {
        let (frames, channels) = (self.frames, self.channels());
        let [clips, height, width] = unpack_shape_contract!(
            ["clips" * "frames", "channels", "height", "width"],
            &input.dims(),
            &["clips", "height", "width"],
            &[("frames", frames), ("channels", channels)]
        );
        let positions = height * width;
        let sequences = clips * positions;

        // `[clips · positions, frames, channels]`: a sequence per clip and
        // position.
        let x = self
            .norm
            .forward(input.clone())
            .reshape([clips, frames, channels, positions])
            .permute([0, 3, 1, 2])
            .reshape([sequences, frames, channels]);
        let x = self.proj_in.forward(x);

        let device = x.device();
        let table = self
            .position_table((&device, x.dtype()))
            .unsqueeze_dim::<3>(0);
        let rotary: RotaryEmbedding = RotaryEmbeddingConfig::new(frames, self.head_dim())
            .with_rotary_dim(Some(0))
            .init(&device);
        let x = self
            .layers
            .iter()
            .fold(x, |x, layer| layer.forward(x, &table, &rotary));

        let x = self
            .proj_out
            .forward(x)
            .reshape([clips, positions, frames, channels])
            .permute([0, 2, 3, 1])
            .reshape([clips * frames, channels, height, width]);
        x + input
    }

    /// Applies the attention to one frame of each of a batch of streams,
    /// after its earlier frames: Video-Depth-Anything's streaming mode, a
    /// frame at a time with the frames before it cached.
    ///
    /// Each attention sublayer's sequence is the history's normed inputs at
    /// that sublayer ([`FrameSelfAttentionCache`]), oldest first, then the
    /// frame's own; the position table's first `history + 1` rows are added
    /// to it, and the frame's token attends over the whole sequence. The
    /// residual stream, the feed-forward and the projections are the frame's
    /// alone. With no history, it is [`forward`](Self::forward) over a clip
    /// of one frame.
    ///
    /// # Arguments
    ///
    /// - `input`: `[streams, channels, height, width]`, a frame of each stream.
    /// - `history`: the caches of the frames it attends to, oldest first; at
    ///   most [`frames`](FrameSelfAttentionMeta::frames)` - 1`, each of a frame
    ///   of the same streams and map size.
    ///
    /// # Returns
    ///
    /// The frame's output, `[streams, channels, height, width]`, and its
    /// cache, for the frames after it.
    ///
    /// # Panics
    ///
    /// When the channels are not the attention's, the history holds
    /// `frames` caches or more, or a cache is not of this attention's
    /// sublayers, streams and map size.
    pub fn forward_streaming(
        &self,
        input: Tensor<4>,
        history: &[&FrameSelfAttentionCache],
    ) -> (Tensor<4>, FrameSelfAttentionCache) {
        let channels = self.channels();
        let [streams, height, width] = unpack_shape_contract!(
            ["streams", "channels", "height", "width"],
            &input.dims(),
            &["streams", "height", "width"],
            &[("channels", channels)]
        );
        let length = history.len() + 1;
        assert!(
            length <= self.frames,
            "a frame attention over {} frames attends to at most {} earlier ones, not {}",
            self.frames,
            self.frames - 1,
            history.len()
        );
        let positions = height * width;
        let sequences = streams * positions;
        let sublayers = self.layers() * self.attentions();
        let history: Vec<&[Tensor<3>]> = history.iter().map(|h| h.tokens.as_slice()).collect();
        for (f, tokens) in history.iter().enumerate() {
            assert_eq!(
                tokens.len(),
                sublayers,
                "history[{f}]: a cache of each of the {sublayers} attention sublayers"
            );
            for t in tokens.iter() {
                assert_eq!(
                    t.dims(),
                    [sequences, 1, channels],
                    "history[{f}]: a cache of {streams} streams of {height}x{width} maps"
                );
            }
        }

        // `[streams · positions, 1, channels]`: a sequence per stream and
        // position.
        let x = self
            .norm
            .forward(input.clone())
            .reshape([streams, channels, positions])
            .swap_dims(1, 2)
            .reshape([sequences, 1, channels]);
        let x = self.proj_in.forward(x);

        let device = x.device();
        let table = self
            .position_table((&device, x.dtype()))
            .narrow(0, 0, length)
            .unsqueeze_dim::<3>(0);
        let rotary: RotaryEmbedding = RotaryEmbeddingConfig::new(length, self.head_dim())
            .with_rotary_dim(Some(0))
            .init(&device);
        let mut tokens = Vec::with_capacity(sublayers);
        let attentions = self.attentions();
        let x = self.layers.iter().enumerate().fold(x, |x, (l, layer)| {
            layer.forward_streaming(x, &table, &rotary, &history, l * attentions, &mut tokens)
        });

        let x = self
            .proj_out
            .forward(x)
            .reshape([streams, positions, channels])
            .swap_dims(1, 2)
            .reshape([streams, channels, height, width]);
        (x + input, FrameSelfAttentionCache { tokens })
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        nn::BatchNormConfig,
        tensor::{
            DType,
            Distribution,
        },
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::{
            IDENTICAL,
            assert_meta,
            assert_tensors_close,
            cpu_device,
            seeded_tensor,
        },
    };

    /// A config off its defaults in every field: 24 channels in 3 heads, a
    /// 4-frame window, 2 layers of 3 attentions, a feed-forward of 2x, a
    /// group norm of 6 groups, an RMS token norm, a timescale of 500.
    fn non_default() -> FrameSelfAttentionConfig {
        FrameSelfAttentionConfig::new(24, 3, 4)
            .with_layers(2)
            .with_attentions(3)
            .with_ff_ratio(2)
            .with_map_norm(GroupNormConfig::new(6, 0).into())
            .with_token_norm(burn::nn::RmsNormConfig::new(0).into())
            .with_position_max_timescale(500.0)
    }

    /// The config and the module answer the meta alike, on a config off its
    /// defaults in every field; the module holds its layers, attentions and
    /// feed-forwards as the config says.
    #[test]
    #[serial]
    fn test_meta_agrees() {
        let config = non_default();
        let module: FrameSelfAttention = config.init(&cpu_device());
        assert_meta!([config, module] => {
            channels: 24,
            heads: 3,
            frames: 4,
            layers: 2,
            attentions: 3,
            d_ff: 48,
            position_max_timescale: 500.0,
            head_dim: 8,
        });
        assert!(module.layers.iter().all(|l| l.norms.len() == 3));
        let attention = &module.layers[1].attentions[2];
        assert_eq!(
            (attention.layer_index, attention.n_kv_heads()),
            (5, 3),
            "numbered on through the layers; as many key and value heads as query heads"
        );
        assert!(attention.c_q.bias.is_none() && attention.c_proj.bias.is_some());
        let defaults = FrameSelfAttentionConfig::new(64, 8, 32);
        assert_eq!(
            (defaults.layers, defaults.attentions, defaults.d_ff()),
            (1, 2, 256)
        );
    }

    /// The position table is the interleaved sinusoid table of the window and
    /// the width, in the options' dtype.
    #[test]
    fn test_position_table() {
        let device = cpu_device();
        let config = non_default();
        let table = config.position_table((&device, DType::F32));
        assert_eq!((table.dims(), table.dtype()), ([4, 24], DType::F32));
        assert_tensors_close(
            &table,
            &interleaved_sinusoid_table(4, 24, 500.0, &device),
            IDENTICAL,
        );
    }

    /// Each clip is its own: a two-clip batch is each clip's batch, one after
    /// the other; the output keeps the input's shape.
    #[test]
    #[serial]
    fn test_clips_do_not_mix() {
        let device = cpu_device();
        let attn: FrameSelfAttention = non_default().init(&device);
        let x = seeded_tensor::<4>(7, [8, 24, 2, 3], Distribution::Default, &device);
        let both = attn.forward(x.clone());
        assert_eq!(both.dims(), [8, 24, 2, 3]);
        for clip in 0..2 {
            let frames = clip * 4..(clip + 1) * 4;
            assert_tensors_close(
                &both.clone().slice_dim(0, frames.clone()),
                &attn.forward(x.clone().slice_dim(0, frames)),
                crate::support::testing::ROUNDING,
            );
        }
    }

    /// A step of frame attention takes its channels and keeps the map's
    /// channels and resolution.
    #[test]
    #[serial]
    fn test_map_step() {
        use crate::blocks::maps::{
            MapStep2d,
            MapStep2dConfig,
            MapStep2dMeta,
        };

        let config = MapStep2dConfig::FrameAttention(non_default());
        let step: MapStep2d = config.init(&cpu_device());
        for meta in [&config as &dyn MapStep2dMeta, &step] {
            assert_eq!(meta.in_channels(), Some(24));
            assert_eq!(meta.out_channels_for(24), 24);
            assert_eq!(meta.stride(), [1, 1]);
            assert_eq!(meta.try_output_resolution([3, 5]).unwrap(), [3, 5]);
        }
        let x = seeded_tensor::<4>(3, [4, 24, 3, 5], Distribution::Default, &cpu_device());
        assert_eq!(step.forward(x).dims(), [4, 24, 3, 5]);
    }

    /// With no history, the streaming forward is the forward over a clip of
    /// one frame (a window of 1, the same weights); its cache is each
    /// attention sublayer's normed tokens, a sequence per stream and
    /// position.
    #[test]
    #[serial]
    fn test_streaming_without_history_is_one_frame() {
        let device = cpu_device();
        let attn: FrameSelfAttention = non_default().init(&device);
        let one = FrameSelfAttention {
            frames: 1,
            ..attn.clone()
        };
        let x = seeded_tensor::<4>(11, [2, 24, 2, 3], Distribution::Default, &device);
        let (y, cache) = attn.forward_streaming(x.clone(), &[]);
        assert_tensors_close(&y, &one.forward(x), crate::support::testing::ROUNDING);
        assert_eq!(cache.tokens.len(), 2 * 3);
        assert!(cache.tokens.iter().all(|t| t.dims() == [2 * 6, 1, 24]));
    }

    /// A frame streamed after its clip's earlier frames is the windowed
    /// forward's last frame, where the cache of an earlier frame does not
    /// depend on its own history: one layer of one attention, whose normed
    /// input is the frame's alone. Two streams at once are two clips, each
    /// its own.
    #[test]
    #[serial]
    fn test_streaming_one_attention_is_the_windows_last_frame() {
        let device = cpu_device();
        let config = FrameSelfAttentionConfig::new(24, 3, 4)
            .with_attentions(1)
            .with_map_norm(GroupNormConfig::new(6, 0).into());
        let attn: FrameSelfAttention = config.init(&device);
        // Two clips of 4 frames, clip-major.
        let clips = seeded_tensor::<4>(12, [8, 24, 2, 3], Distribution::Default, &device);
        let windowed = attn.forward(clips.clone());

        let mut caches: Vec<FrameSelfAttentionCache> = Vec::new();
        let mut last = None;
        for f in 0..4 {
            // Frame `f` of each clip: one per stream.
            let frame = Tensor::cat(
                (0..2)
                    .map(|c| clips.clone().narrow(0, c * 4 + f, 1))
                    .collect(),
                0,
            );
            let history: Vec<&FrameSelfAttentionCache> = caches.iter().collect();
            let (y, cache) = attn.forward_streaming(frame, &history);
            caches.push(cache);
            last = Some(y);
        }
        let expected = Tensor::cat(
            (0..2)
                .map(|c| windowed.clone().narrow(0, c * 4 + 3, 1))
                .collect(),
            0,
        );
        assert_tensors_close(&last.unwrap(), &expected, crate::support::testing::ROUNDING);
    }

    /// A history of the window's frames or more, or of caches of another
    /// attention's sublayers, panics.
    #[test]
    #[serial]
    fn test_streaming_refusals() {
        let device = cpu_device();
        let attn: FrameSelfAttention = non_default().init(&device);
        let x = seeded_tensor::<4>(13, [1, 24, 2, 3], Distribution::Default, &device);
        let (_, cache) = attn.forward_streaming(x.clone(), &[]);
        let full = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            attn.forward_streaming(x.clone(), &[&cache; 4])
        }));
        assert!(
            full.is_err(),
            "a window of 4 attends to at most 3 earlier frames"
        );
        let short = FrameSelfAttentionCache {
            tokens: cache.tokens[..1].to_vec(),
        };
        let other = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            attn.forward_streaming(x.clone(), &[&short])
        }));
        assert!(other.is_err(), "a cache of each of the 6 sublayers");
    }

    /// A map sequence's frame attentions, the nested ones in a residual's
    /// path, a drop's steps and an aggregation's chain too, meet
    /// `forward_with_frame_attention`'s `attend` once each, in
    /// `frame_windows`' order; run by their own forward, it is the plain
    /// forward.
    #[test]
    #[serial]
    fn test_forward_with_frame_attention_meets_each_in_order() {
        use burn::nn::conv::Conv2dConfig;

        use crate::blocks::{
            conv::ConvBlock2dConfig,
            maps::{
                MapAggregate2dConfig,
                MapAggregateEntryConfig,
                MapDrop2dConfig,
                MapResidual2dConfig,
                MapSeq2d,
                MapSeq2dConfig,
                MapSeq2dMeta,
                MapStep2dConfig,
            },
        };

        let attention = |frames: usize| {
            MapStep2dConfig::FrameAttention(
                FrameSelfAttentionConfig::new(24, 3, frames)
                    .with_map_norm(GroupNormConfig::new(6, 0).into()),
            )
        };
        let conv =
            |channels: [usize; 2]| ConvBlock2dConfig::new(Conv2dConfig::new(channels, [1, 1]));
        let config = MapSeq2dConfig::new(vec![
            attention(2),
            MapStep2dConfig::Residual(MapResidual2dConfig::new(MapSeq2dConfig::new(vec![
                attention(2),
            ]))),
            MapStep2dConfig::Drop(MapDrop2dConfig::around(attention(2))),
            MapStep2dConfig::Aggregate(MapAggregate2dConfig::new(
                MapAggregateEntryConfig::Whole(conv([24, 24])),
                MapSeq2dConfig::new(vec![attention(2)]),
                conv([48, 24]),
            )),
        ]);
        let device = cpu_device();
        let seq: MapSeq2d = config.init(&device);
        assert_eq!(seq.frame_windows(), [2, 2, 2, 2]);
        let x = seeded_tensor::<4>(14, [4, 24, 2, 3], Distribution::Default, &device);
        let mut met: Vec<usize> = Vec::new();
        let y = seq.forward_with_frame_attention(x.clone(), &mut |a, x| {
            met.push(core::ptr::from_ref(a) as usize);
            a.forward(x)
        });
        assert_eq!(met.len(), 4);
        met.sort_unstable();
        met.dedup();
        assert_eq!(met.len(), 4, "each frame attention once");
        assert_tensors_close(&y, &seq.forward(x), IDENTICAL);
    }

    /// No width, heads, window, layers, attentions or feed-forward; an odd
    /// width; heads that do not divide it; a last-axis map norm; a channel
    /// token norm; groups that do not divide the width: each refused, naming
    /// the field.
    #[test]
    fn test_refusals() {
        let illegal = |config: FrameSelfAttentionConfig, field: &'static str| {
            ErrorMatcher::constraint()
                .constraint_on("FrameSelfAttentionConfig", field)
                .assert_err(&config.try_validate());
        };
        let config = || FrameSelfAttentionConfig::new(64, 8, 4);
        illegal(FrameSelfAttentionConfig::new(0, 8, 4), "channels");
        illegal(FrameSelfAttentionConfig::new(64, 0, 4), "heads");
        illegal(FrameSelfAttentionConfig::new(64, 8, 0), "frames");
        illegal(config().with_layers(0), "layers");
        illegal(config().with_attentions(0), "attentions");
        illegal(config().with_ff_ratio(0), "ff_ratio");
        illegal(FrameSelfAttentionConfig::new(63, 7, 4), "channels");
        illegal(FrameSelfAttentionConfig::new(64, 6, 4), "channels");
        illegal(
            config().with_map_norm(BunsenLayerNormConfig::new(0).into()),
            "map_norm",
        );
        illegal(
            config().with_token_norm(BatchNormConfig::new(0).into()),
            "token_norm",
        );
        let module: BunsenResult<FrameSelfAttention> =
            FrameSelfAttentionConfig::new(48, 8, 4).try_init(&cpu_device());
        ErrorMatcher::constraint()
            .constraint_on("GroupNormConfig", "num_channels")
            .assert_err(&module);
    }
}

/// Parity with upstream Video-Depth-Anything's `TemporalModule`, on the
/// seeded toys `validation/tools/gen_video_depth_anything_toy_fixtures.py`
/// writes.
#[cfg(all(test, feature = "store"))]
mod reference_tests {
    use alloc::string::String;

    use burn::{
        store::bridge,
        tensor::DType,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        burner::module::{
            DTypeMapper,
            Rekey,
            TensorLoadRowSplit,
        },
        data::formats::split_rows,
        support::testing::{
            NamedBound,
            TestBackend,
            ToyFixture,
            cpu_device,
            guarded_performance_device,
            testdata,
        },
    };

    /// Upstream's names onto a [`FrameSelfAttention`]'s: `transformer_blocks`
    /// are `layers`, `attention_blocks` `attentions`, `to_{q,k,v}` and
    /// `to_out.0` the attention's `c_{q,k,v}` and `c_proj`; the `GEGLU`'s
    /// fused `proj` (split by [`GEGLU_SPLIT`]) is the gated block's `up_proj`
    /// and `gate_proj`, its `net.2` the `down_proj`. The position tables
    /// (`pos_encoder.pe`) are left out.
    fn upstream_rekey() -> Rekey {
        let attention = Rekey::drop_rest()
            .rename("to_q.", "c_q.")
            .rename("to_k.", "c_k.")
            .rename("to_v.", "c_v.")
            .rename("to_out.0.", "c_proj.");
        let layer = Rekey::drop_rest()
            .mount_indexed("attention_blocks.", "attentions.", attention)
            .rename("norms.", "norms.")
            .rename("ff_norm.", "ff_norm.")
            .rename("ff.net.0.proj_up.", "ff.up_proj.")
            .rename("ff.net.0.proj_gate.", "ff.gate_proj.")
            .rename("ff.net.2.", "ff.down_proj.");
        Rekey::drop_rest().mount(
            "temporal_transformer.",
            "",
            Rekey::drop_rest()
                .rename("norm.", "norm.")
                .rename("proj_in.", "proj_in.")
                .rename("proj_out.", "proj_out.")
                .mount_indexed("transformer_blocks.", "layers.", layer),
        )
    }

    /// The `GEGLU`'s fused projection: its first half the hidden values, its
    /// second the gate.
    const GEGLU_SPLIT: [(&str, [&str; 2]); 2] = [
        (
            ".ff.net.0.proj.weight",
            [".ff.net.0.proj_up.weight", ".ff.net.0.proj_gate.weight"],
        ),
        (
            ".ff.net.0.proj.bias",
            [".ff.net.0.proj_up.bias", ".ff.net.0.proj_gate.bias"],
        ),
    ];

    /// The toy `stem`'s module, `config`, loaded from its fixture on
    /// `device`: every parameter loaded, and nothing left but the position
    /// tables, each within f32 rounding of the computed table.
    fn load(
        stem: &str,
        config: &FrameSelfAttentionConfig,
        device: &Device,
    ) -> (FrameSelfAttention, ToyFixture) {
        let mut fixture = ToyFixture::load(
            testdata!(&format!("depth_anything/{stem}.safetensors")),
            device,
        );
        let mut module: FrameSelfAttention = config.init(device);
        let splits = GEGLU_SPLIT.map(|(fused, parts)| TensorLoadRowSplit::equal(fused, parts));
        let tensors = split_rows(fixture.take_weights(), &splits).expect("split the GEGLU");
        let computed: Tensor<2> = module.position_table((device, DType::F32));
        let mut tables = 0;
        for tensor in &tensors {
            if tensor.name.ends_with(".pos_encoder.pe") {
                let pe: Tensor<3> =
                    Tensor::from_data(bridge::to_data(tensor).expect("read a table"), device);
                let gap: f64 = (pe.squeeze_dim::<2>(0) - computed.clone())
                    .abs()
                    .max()
                    .into_scalar();
                assert!(
                    gap < 2e-6,
                    "{}: {gap:e} from the computed table",
                    tensor.name
                );
                tables += 1;
            }
        }
        assert_eq!(tables, config.layers * config.attentions);
        let loaded = upstream_rekey()
            .load(&mut module, tensors, None)
            .expect("load the reference's weights");
        let unused: Vec<&String> = loaded
            .unused
            .iter()
            .filter(|name| !name.ends_with(".pos_encoder.pe"))
            .collect();
        assert!(unused.is_empty(), "unused: {unused:?}");
        (module, fixture)
    }

    /// The f32 toys' bound against upstream: measured `3.8e-6` on wgpu and
    /// `6.3e-3` on CUDA (its f32 matmuls run in TF32).
    const F32_BOUND: NamedBound = NamedBound::new("frame attention f32 against upstream", 1e-5)
        .on_backend(TestBackend::Cuda, 1e-2);

    /// The f64 toys' bound against upstream (measured: `8.9e-15`).
    const F64_BOUND: NamedBound = NamedBound::new("frame attention f64 against upstream", 1e-12);

    /// The toy `stem` against upstream: in f32 on the test device, held to
    /// [`F32_BOUND`]; in f64 on the CPU, against the run with float64
    /// position tables (`exact_y`), held to [`F64_BOUND`].
    fn check(
        stem: &str,
        config: FrameSelfAttentionConfig,
    ) {
        let (device, _memory) = guarded_performance_device();
        let (module, fixture) = load(stem, &config, &device);
        let y = module.forward(fixture.io("x"));
        let expected: Tensor<4> = fixture.io("y");
        assert_eq!(y.dims(), expected.dims());
        let f32_gap: f64 = (y - expected).abs().max().into_scalar();
        eprintln!("{stem} f32: off by at most {f32_gap:.2e}");
        F32_BOUND.assert_holds(&format!("{stem} in f32"), f32_gap, &device);

        let cpu = cpu_device();
        if !cpu.supports_dtype(DType::F64) {
            return;
        }
        let (module, fixture) = load(stem, &config, &cpu);
        let module = module.map(&mut DTypeMapper::new(DType::F64));
        let table = module.position_table((&cpu, DType::F64));
        let exact_table = fixture.io_as::<2>("exact_pe", DType::F64);
        let table_gap: f64 = (table - exact_table).abs().max().into_scalar();
        assert!(table_gap < 1e-15, "the f64 table: {table_gap:e}");
        let y = module.forward(fixture.io_as::<4>("x", DType::F64));
        assert_eq!(y.dtype(), DType::F64);
        let f64_gap: f64 = (y - fixture.io_as::<4>("exact_y", DType::F64))
            .abs()
            .max()
            .into_scalar();
        eprintln!("{stem} f64: off by at most {f64_gap:.2e}");
        F64_BOUND.assert_holds(&format!("{stem} in f64"), f64_gap, &cpu);
    }

    /// Video-Depth-Anything's module: 64 channels in 8 heads, one layer of
    /// two attentions, 32 groups, a 5-frame window; 2 clips of 3x4 maps.
    #[test]
    #[serial]
    fn test_vda_temporal_module_is_upstreams() {
        check("vda_temporal_toy", FrameSelfAttentionConfig::new(64, 8, 5));
    }

    /// The module with its other knobs moved: 48 channels in 4 heads, two
    /// layers of one attention, 16 groups, a 3-frame window; 3 clips of 2x5
    /// maps.
    #[test]
    #[serial]
    fn test_deep_temporal_module_is_upstreams() {
        check(
            "vda_temporal_deep_toy",
            FrameSelfAttentionConfig::new(48, 4, 3)
                .with_layers(2)
                .with_attentions(1)
                .with_map_norm(GroupNormConfig::new(16, 0).with_epsilon(1e-6).into()),
        );
    }
}
