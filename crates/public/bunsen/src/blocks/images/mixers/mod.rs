//! # Spatial mixers
//!
//! The spatial mixer of a conv net's residual unit is the conv that strides,
//! a bottleneck's `3x3`. These blocks take its place, each more than one conv:
//!
//! - [`Res2Conv`]: a scale split. The channels split into `scale` chunks; each
//!   chunk but the last is convolved, after the first adding the previous
//!   branch's output, so the receptive field grows branch by branch.
//! - [`SplitAttn`]: split attention. A grouped conv widens to `radix` splits,
//!   and an attention over their sum weighs them per channel.
//! - [`SelectiveKernel`]: a selective kernel. Paths of two receptive fields,
//!   and an attention over their sum that weighs them per channel.
//!
//! Each keeps its upstream's parameter names where the conv net's
//! conventions allow (`convs.{k}.conv`, `convs.{k}.norm`), and is a
//! [`MapStep2d`](crate::blocks::maps::MapStep2d) kind, which a conv net's
//! unit holds where its mixer goes, chosen by its
//! [`ConvMixerKind`](crate::blocks::images::models::conv_net::ConvMixerKind).
//!
//! ## Discussion
//!
//! - [`Res2Conv`] is `Res2Net`'s scale split ([Gao et al.
//!   2019][ref:gao2019res2]), timm's `Bottle2neck`'s `convs`.
//! - [`SplitAttn`] is `ResNeSt`'s split attention ([Zhang et al.
//!   2020][ref:zhang2020resnest]), timm's `SplitAttn`.
//! - [`SelectiveKernel`] is `SKNet`'s selective kernel ([Li et al.
//!   2019][ref:li2019sk]), timm's `SelectiveKernel`.
//!
//! The parameter names (`convs.{k}.conv`, `convs.{k}.norm`) are timm's where
//! the conv net's conventions allow.
//!
//! [ref:gao2019res2]: https://arxiv.org/abs/1904.01169
//! [ref:li2019sk]: https://arxiv.org/abs/1903.06586
//! [ref:zhang2020resnest]: https://arxiv.org/abs/2004.08955

mod res2;
mod selective_kernel;
mod split_attn;

pub use res2::*;
pub use selective_kernel::*;
pub use split_attn::*;
