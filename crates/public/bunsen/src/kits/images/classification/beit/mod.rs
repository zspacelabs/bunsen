//! # `BEiT`
//!
//! `BEiT` ([Bao et al. 2021][ref:bao2021beit]) and
//! `BEiT` v2 ([Peng et al. 2022][ref:peng2022beitv2]), with
//! the checkpoints `timm` publishes: image transformers pretrained by
//! masked image modelling, then fine-tuned to classify. `BEiT` v2 is the
//! same tree, trained another way.
//!
//! [`pretrained`] turns names into loaded models. The built-in catalog's
//! architecture classes, each a [`BeitContractConfig`], name the 7 geometries,
//! by timm's architecture names (`beit_base_patch16_224` to
//! `beit_large_patch16_512`, `beitv2_base_patch16_224`,
//! `beitv2_large_patch16_224`), and [`default_beit_factory`](pretrained::default_beit_factory) loads timm's
//! hub repos of them (`timm/beit_base_patch16_224.in22k_ft_in22k_in1k`).
//!
//! # The model
//!
//! A `BEiT` is the generic vision encoder,
//! [`VisionEncoderModel`](crate::blocks::transformers::models::vision_encoder::VisionEncoderModel):
//! the kit has no model type of its own. [`BeitContractConfig`] is the
//! policy: the `ViT` of its geometry
//! ([`ViTContractConfig`](crate::kits::images::classification::vit::ViTContractConfig)),
//! and `BEiT`'s attention, whose query and value projections are biased and
//! whose key projection is not, and which adds each layer's own relative
//! position bias over the patch grid and the class token
//! ([`position_bias`](crate::blocks::transformers::attention::position_bias)),
//! where a `ViT` adds a position embedding. The checkpoints are timm's `Beit`
//! state dicts ([`interop`]).
//!
//! [ref:bao2021beit]: https://arxiv.org/abs/2106.08254
//! [ref:peng2022beitv2]: https://arxiv.org/abs/2208.06366

pub mod pretrained;

pub mod interop;

mod contract;

#[cfg(all(test, feature = "store"))]
mod toy_tests;

pub use contract::*;
