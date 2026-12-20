//! # `ViT`
//!
//! The Vision Transformer family of image models
//! ([Dosovitskiy et al. 2020][ref:dosovitskiy2020]), with the
//! checkpoints `timm` publishes. A `ViT` cuts an image into square patches,
//! embeds each as a token, puts a class token (and register tokens) before
//! them, adds a learnt position embedding, runs a transformer encoder over
//! the sequence, and pools it for a classifier head. The patch size, the
//! width, the depth, the heads and the image size name the variant
//! (`vit_base_patch16_224`); later weight sets keep the tree and turn its
//! knobs: the CLIP image towers normalise the tokens before the first layer,
//! `DINOv2` adds register tokens and layer scale, `SigLIP`'s `gap` towers drop
//! the class token for the mean, and its `map` towers pool by a learned query's
//! attention; C-RADIO drops the final norm; `AIMv2` takes a `SwiGLU` MLP, RMS
//! norms and no biases; `BEiT3` normalizes inside its attention and its MLP.
//! The hybrids (timm's `vision_transformer_hybrid.py`, `R50+ViT-B/16`) run
//! the images through a `ResNetV2` first and cut its map in patches.
//!
//! [`pretrained`] turns names into loaded models.
//! [`ViTContractConfig`]'s architecture classes, in the built-in catalog, name
//! the 142 geometries, by timm's architecture names, generated from timm's own
//! entrypoints (by `tools/gen_vit_prefabs.py`, a script in git history at
//! 56c79ebb), and [`default_vit_factory`](pretrained::default_vit_factory) is the index of
//! 305 timm hub repos (`timm/vit_base_patch16_224.augreg2_in21k_ft_in1k`).
//!
//! # The model
//!
//! A `ViT` is the generic vision encoder,
//! [`VisionEncoderModel`](crate::blocks::transformers::models::vision_encoder::VisionEncoderModel):
//! the kit has no model type of its own. [`ViTContractConfig`], the image
//! kits' shared `ViT` policy
//! ([`support::vit`](crate::kits::images::support::vit), re-exported here),
//! is the policy in timm's terms (the image and patch sizes, the width,
//! depth and heads, the MLP ratio, the `qkv` bias, the class and register
//! tokens, the position embedding's reach, CLIP's pre-norm, the head's pool
//! and norm, layer scale, the blocks' norm placement, the final norm, the
//! MLP's and the norms' kinds, the projections' biases, the norms' epsilon,
//! the activation, a hybrid's backbone) and lowers to the generic structure;
//! `init` builds the model through it.
//!
//! The model's parameter paths are the vision encoder's own; [`interop`]
//! maps timm's names onto them
//! ([`vit_rekey`](interop::timm::vit_rekey)).
//!
//! # Compatibility
//!
//! The kit aims for parity with `timm`'s `vision_transformer.py` and
//! `vision_transformer_hybrid.py`. Missing today:
//!
//! * the `prr` pool
//! * timm's `dynamic_img_size`: its `resample_abs_pos_embed` is antialiased
//!   bicubic (torch's `a = -0.5` filter). The vision encoder runs at other
//!   sizes by `transformers`' and upstream `DINOv2`'s unantialiased rules
//!   ([`PosEmbedResample`](crate::blocks::images::patching::pos_embed_resample::PosEmbedResample)),
//!   which the policy does not set
//! * the hybrids on timm's `ResNet`s (`vit_small_resnet26d_224`, untrained) and
//!   `MobileCLIP`'s (`vit_base_mci_224`), the parallel blocks
//!   (`ParallelScalingBlock`, `DiffParallelScalingBlock`) and differential
//!   attention
//! * QK-norm
//!
//! [ref:dosovitskiy2020]: https://arxiv.org/abs/2010.11929

pub mod pretrained;

pub mod interop;

#[cfg(all(test, feature = "store"))]
mod toy_tests;

pub use crate::kits::images::support::vit::*;
