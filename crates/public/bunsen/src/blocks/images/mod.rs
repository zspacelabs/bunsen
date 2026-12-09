//! # Vision blocks
//!
//! Blocks for image models: anti-aliased downsampling ([`anti_alias`]),
//! channel attention and self-attention over a map's positions
//! ([`attention`]), structured
//! drop layers ([`mod@drop`]), the residual units' spatial mixers
//! ([`mixers`]), patch embedding ([`patching`]), feature pyramids
//! ([`pyramid`]: their fusion), and whole models ([`models`]: the generic
//! conv net). The convolution blocks are domain
//! neutral, so they live in [`crate::blocks::conv`].

pub mod anti_alias;
pub mod attention;
pub mod drop;
pub mod mixers;
pub mod models;
pub mod patching;
pub mod pyramid;
