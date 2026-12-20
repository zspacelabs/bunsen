//! # `ResNetV2`
//!
//! The pre-activation `ResNet` (`ResNetV2`,
//! [He et al. 2016][ref:he2016id]) and Big Transfer
//! (`BiT`, [Kolesnikov et al. 2020][ref:kolesnikov2020]), with the
//! checkpoints `timm` publishes: Google's `BiT` towers (`ImageNet`-21k, and
//! their 1k fine-tunes at 448-480) and timm's own `ResNetV2`s. A `ResNetV2`
//! normalizes and activates each unit's input before its convs, not after;
//! `BiT` adds weight standardization to every conv and group norms.
//!
//! [`pretrained`] turns names into loaded models.
//! The built-in catalog's architecture classes, each a
//! [`ResNetV2ContractConfig`], name the geometries, by timm's architecture
//! names, generated from timm's own entrypoints
//! (by `tools/gen_resnetv2_prefabs.py`, a script in git history at 56c79ebb), and [`default_resnetv2_factory`](pretrained::default_resnetv2_factory) is the
//! index of timm's hub repos (`timm/resnetv2_50x1_bit.goog_in21k_ft_in1k`).
//!
//! # The model
//!
//! A `ResNetV2` is the generic conv net,
//! [`ConvNetModel`](crate::blocks::images::models::conv_net::ConvNetModel):
//! the kit has no model type of its own. [`ResNetV2ContractConfig`], the
//! image kits' shared `ResNetV2` policy
//! ([`support::resnetv2`](crate::kits::images::support::resnetv2),
//! re-exported here), is the policy in timm's terms (the depths and widths,
//! the width factor, the stem, the conv's weight standardization, the norm,
//! basic or bottleneck units, the shortcut's pool) and lowers to the conv
//! net's. Not pre-activation, with
//! SAME-padded convs, it is the hybrid `ViT`'s backbone (timm's `_resnetv2`),
//! which the `vit` kit builds; it has no checkpoints of its own.
//!
//! The model's parameter paths are the conv net's own; [`interop`] maps
//! timm's names onto them
//! ([`resnetv2_rekey`](interop::timm::resnetv2_rekey)).
//!
//! # Compatibility
//!
//! The kit aims for parity with `timm`'s `resnetv2.py`. Missing today:
//!
//! * the non-pre-activation `ResNetV2` (`preact=False`, `stem_type='same'`),
//!   the hybrid `ViT`s' backbone, which has no hub weights of its own
//!
//! [ref:he2016id]: https://arxiv.org/abs/1603.05027
//! [ref:kolesnikov2020]: https://arxiv.org/abs/1912.11370

pub mod pretrained;

pub mod interop;

#[cfg(all(test, feature = "store"))]
mod toy_tests;

pub use crate::kits::images::support::resnetv2::*;
