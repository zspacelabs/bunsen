//! # `CaiT`
//!
//! `CaiT` ([Touvron et al. 2021][ref:touvron2021cait]), "going
//! deeper with image transformers", with the checkpoints `timm` publishes:
//! image transformers whose class token joins only after the transformer,
//! in a few class-attention layers.
//!
//! [`pretrained`] turns names into loaded models. The built-in catalog's
//! architecture classes, each a [`CaitContractConfig`], name the 10 geometries,
//! by timm's architecture names (`cait_xxs24_224` to `cait_m48_448`), and
//! [`default_cait_factory`](pretrained::default_cait_factory) loads timm's
//! hub repos of them (`timm/cait_s24_224.fb_dist_in1k`).
//!
//! # The model
//!
//! A `CaiT` is the generic vision encoder,
//! [`VisionEncoderModel`](crate::blocks::transformers::models::vision_encoder::VisionEncoderModel):
//! the kit has no model type of its own. [`CaitContractConfig`] is the
//! policy: the `ViT` of its geometry
//! ([`ViTContractConfig`](crate::kits::images::classification::vit::ViTContractConfig)),
//! with talking-heads attention, which mixes the heads' scores before the
//! softmax and their weights after it
//! ([`talking_heads`](crate::blocks::transformers::attention::talking_heads)),
//! and a class-attention tail, which brings the class token after the
//! transformer and updates it alone
//! ([`ClassAttentionTail`](crate::blocks::transformers::models::vision_encoder::ClassAttentionTail)).
//! The checkpoints are timm's `Cait` state dicts ([`interop`]).
//!
//! [ref:touvron2021cait]: https://arxiv.org/abs/2103.17239

pub mod pretrained;

pub mod interop;

mod contract;

#[cfg(all(test, feature = "store"))]
mod toy_tests;

pub use contract::*;
