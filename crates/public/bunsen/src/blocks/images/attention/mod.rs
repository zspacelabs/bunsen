//! # Attention over maps
//!
//! ## Channel attention
//!
//! Blocks that rescale a feature map's channels by gates computed from the
//! map itself: `x * sigmoid(f(mean(x)))`, `f` a small net over the channels'
//! spatial means. Each is a kind of the [`ChannelAttention`] seam, the
//! attention slot of a conv net's residual unit:
//!
//! - [`SqueezeExcite`]: a `1x1` conv down to a reduction, an activation, and
//!   a `1x1` conv back (Squeeze-and-Excitation,
//!   [arXiv:1709.01507](https://arxiv.org/abs/1709.01507); timm's
//!   `SEModule`).
//! - [`Eca`]: one `1d` conv across the channels, its kernel sized from their
//!   count (ECA-Net, [arXiv:1910.03151](https://arxiv.org/abs/1910.03151);
//!   timm's `EcaModule`).
//!
//! The configs size themselves as timm's do from a channel count
//! ([`SqueezeExciteConfig::timm`], [`EcaConfig::timm`]); their parameters
//! are named as timm's (`fc1`, `fc2`; `conv`).
//!
//! ## Spatial self-attention
//!
//! [`SpatialSelfAttention`] attends over a map's positions: a fused,
//! normed `1x1` projection to queries, keys and values (the queries and keys
//! narrower than the values), multi-head attention over the `height · width`
//! positions, a depthwise-conv positional branch over the values, and a
//! normed `1x1` projection. It is a step kind of a map sequence
//! ([`MapStep2d::SpatialAttention`](crate::blocks::maps::MapStep2d::SpatialAttention)).

mod channel_attention;
mod eca;
mod spatial_self_attention;
mod squeeze_excite;

pub use channel_attention::*;
pub use eca::*;
pub use spatial_self_attention::*;
pub use squeeze_excite::*;
