//! # `XCiT`
//!
//! `XCiT` ([El-Nouby et al. 2021][ref:elnouby2021xcit]),
//! cross-covariance image transformers, with the checkpoints `timm`
//! publishes: image transformers whose attention mixes channels rather than
//! tokens, with a local patch interaction over the grid for the tokens, and
//! whose class token joins only after the transformer.
//!
//! [`pretrained`] turns names into loaded models. The built-in catalog's
//! architecture classes, each an [`XCiTContractConfig`], name the 28
//! geometries, by timm's architecture names (`xcit_nano_12_p16_224` to
//! `xcit_large_24_p8_384`), and [`default_xcit_factory`](pretrained::default_xcit_factory) loads timm's
//! hub repos of them (`timm/xcit_small_12_p16_224.fb_in1k`).
//!
//! # The model
//!
//! An `XCiT` is the generic vision encoder,
//! [`VisionEncoderModel`](crate::blocks::transformers::models::vision_encoder::VisionEncoderModel):
//! the kit has no model type of its own. [`XCiTContractConfig`] is the
//! policy: a conv-stem patch embedding
//! ([`ConvPatchEmbed`](crate::blocks::images::patching::conv_patch_embed::ConvPatchEmbed)),
//! a Fourier position encoding of the patch grid
//! ([`FourierPositionEncoding`](crate::blocks::images::patching::fourier_position::FourierPositionEncoding)),
//! a stack of cross-covariance layers over the patches
//! ([`CrossCovarianceStack`](crate::blocks::transformers::encoders::cross_covariance::CrossCovarianceStack)),
//! and a class-attention tail, which brings the class token after them and
//! updates every token
//! ([`ClassAttentionTail`](crate::blocks::transformers::models::vision_encoder::ClassAttentionTail)).
//! The checkpoints are timm's `Xcit` state dicts ([`interop`]).
//!
//! [ref:elnouby2021xcit]: https://arxiv.org/abs/2106.09681

pub mod pretrained;

pub mod interop;

mod contract;

#[cfg(all(test, feature = "store"))]
mod toy_tests;

pub use contract::*;
