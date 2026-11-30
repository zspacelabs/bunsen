//! # The generic vision encoder
//!
//! [`VisionEncoderModel`]: an optional conv [`VisionBackbone`], a [`PatchEmbed`](crate::blocks::images::patching::patch_embed::PatchEmbed),
//! [`PrefixTokens`](crate::blocks::images::patching::prefix_tokens::PrefixTokens)
//! (the class, distillation and register tokens, and the learnt position
//! embedding), a bidirectional
//! [`DecoderStack`](crate::blocks::transformers::decoders::stack::DecoderStack),
//! a [`ClassAttentionTail`] for `CaiT` and `XCiT`, a [`TokenPool`], and the
//! image models'
//! [`ClassifierHead`](crate::blocks::images::models::classifier_head::ClassifierHead).
//! It has the shape of timm's `VisionTransformer`, and is built from a
//! family's policy.
//!
//! ## The forward
//!
//! As timm's `forward_features` and `forward_head`:
//!
//! 1. the patch embedding cuts the image into patches, one token each; a
//!    hybrid's conv backbone runs first (timm's `HybridEmbed`), and the patch
//!    embedding cuts its last map;
//! 2. the prefix tokens go before them, and the position embedding is added
//!    (over the prefix too, or the patches alone);
//! 3. the transformer's input norm (timm's `norm_pre`), its pre-norm layers
//!    (attention over every token, then an MLP; layer scale on each), and its
//!    final norm; a class-attention tail then puts its class token before the
//!    output tokens and runs its blocks and its norm (timm's `forward_cls`, the
//!    final norm after it);
//! 4. the pool (the class token, a reduction of the patch tokens, or the mean
//!    of the class and distillation tokens), the head's norm (timm's `fc_norm`,
//!    which replaces the final norm), and the classifier, none on a headless
//!    model; a distilled head classifies its two tokens apart and averages the
//!    logits.
//!
//! ## Parameter paths
//!
//! The paths are the model's own; each family's interop rekeys its
//! checkpoints onto them.
//!
//! | part | path |
//! |---|---|
//! | a hybrid's conv backbone | `backbone.net.*`, [`ConvNetModel`](crate::blocks::images::models::conv_net::ConvNetModel)'s |
//! | the patch embedding's conv | `patch_embed.projection` |
//! | the prefix tokens, the position embedding | `tokens.cls_token`, `tokens.dist_token`, `tokens.reg_token`, `tokens.pos_embed` |
//! | the transformer | `stack.*`, [`DecoderStack`](crate::blocks::transformers::decoders::stack::DecoderStack)'s |
//! | a class-attention tail | `class_tail.cls_token`, `class_tail.layers.{i}.*`, `class_tail.norm` |
//! | the head's norm and classifiers | `head.fc_norm`, `head.fc`, `head.fc_dist` |
//!
//! ## Discussion
//!
//! It is the one model type of the `ViT` families: a `ViT` is a
//! `VisionEncoderModel`, built from its family's policy. CLIP's input norm is
//! the transformer's input norm (`norm_pre`).

mod backbone;
mod class_tail;
mod model;
mod pool;

pub use backbone::*;
pub use class_tail::*;
pub use model::*;
pub use pool::*;

#[cfg(test)]
mod tests;
