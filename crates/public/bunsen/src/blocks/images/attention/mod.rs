//! # Attention over maps
//!
//! ## Channel attention
//!
//! Blocks that rescale a feature map's channels by gates computed from the
//! map itself: `x * sigmoid(f(mean(x)))`, `f` a small net over the channels'
//! spatial means. Each is a kind of the [`ChannelAttention`] seam, the
//! attention slot of a conv net's residual unit:
//!
//! - [`SqueezeExcite`]: a `1x1` conv down to a reduction, an activation, and a
//!   `1x1` conv back (squeeze-and-excitation).
//! - [`Eca`]: one `1d` conv across the channels, its kernel sized from their
//!   count (efficient channel attention).
//!
//! The configs size themselves from a channel count
//! ([`SqueezeExciteConfig::timm`], [`EcaConfig::timm`]); their parameters
//! are `fc1`, `fc2` and `conv`.
//!
//! ## Spatial self-attention
//!
//! [`SpatialSelfAttention`] attends over a map's positions: a fused,
//! normed `1x1` projection to queries, keys and values (the queries and keys
//! narrower than the values), multi-head attention over the `height · width`
//! positions, a depthwise-conv positional branch over the values, and a
//! normed `1x1` projection. It is a step kind of a map sequence
//! ([`MapStep2d::SpatialAttention`](crate::blocks::maps::MapStep2d::SpatialAttention)).
//!
//! ## Frame self-attention
//!
//! [`FrameSelfAttention`] attends over a clip's frames at each position of
//! its maps: the batch is clips of a fixed number of frames, one after the
//! other, and each position of a clip is a sequence of frame tokens. A
//! normed map projected to tokens; layers of attention sublayers (a token
//! norm, a sinusoidal position table added, bidirectional attention over the
//! frames, a residual) and a gated `GELU` feed-forward; the tokens projected
//! back and added to the input. It is a step kind of a map sequence
//! ([`MapStep2d::FrameAttention`](crate::blocks::maps::MapStep2d::FrameAttention)).
//! It also streams, a frame at a time, over the cached normed inputs of
//! earlier frames ([`FrameSelfAttentionCache`]).
//!
//! ## Discussion
//!
//! [`SqueezeExcite`] is Squeeze-and-Excitation
//! ([Hu et al. 2018][ref:hu2018]), timm's `SEModule`;
//! [`Eca`] is ECA-Net's
//! ([Wang et al. 2020][ref:wang2020eca]), timm's
//! `EcaModule`. The channel-attention configs size themselves as timm's do,
//! and their parameters carry timm's names (`fc1`, `fc2`; `conv`).
//!
//! [`FrameSelfAttention`] is `AnimateDiff`'s motion module
//! ([Guo et al. 2024][ref:guo2024animatediff]), as Video-Depth-Anything
//! ([Chen et al. 2025][ref:chen2025vda]) runs it over its depth head's maps.
//!
//! [ref:chen2025vda]: https://arxiv.org/abs/2501.12375
//! [ref:guo2024animatediff]: https://arxiv.org/abs/2307.04725
//! [ref:hu2018]: https://arxiv.org/abs/1709.01507
//! [ref:wang2020eca]: https://arxiv.org/abs/1910.03151

mod channel_attention;
mod eca;
mod frame_self_attention;
mod spatial_self_attention;
mod squeeze_excite;

pub use channel_attention::*;
pub use eca::*;
pub use frame_self_attention::*;
pub use spatial_self_attention::*;
pub use squeeze_excite::*;
