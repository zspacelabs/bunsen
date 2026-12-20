//! # The generic vision encoder
//!
//! [`VisionEncoderModel`]: an optional conv [`VisionBackbone`], a
//! [`VisionPatchEmbed`] (a strided
//! [`PatchEmbed`](crate::blocks::images::patching::patch_embed::PatchEmbed),
//! or a conv stem,
//! [`ConvPatchEmbed`](crate::blocks::images::patching::conv_patch_embed::ConvPatchEmbed)),
//! [`PrefixTokens`](crate::blocks::images::patching::prefix_tokens::PrefixTokens)
//! (the class, distillation and register tokens, and the learnt position
//! embedding), a [`VisionEncoderStack`] (a bidirectional
//! [`DecoderStack`](crate::blocks::transformers::decoders::stack::DecoderStack),
//! or a
//! [`CrossCovarianceStack`](crate::blocks::transformers::encoders::cross_covariance::CrossCovarianceStack)),
//! an optional [`ClassAttentionTail`], a [`TokenPool`], and the image models'
//! [`ClassifierHead`](crate::blocks::images::models::classifier_head::ClassifierHead).
//! It is built from a family's policy.
//!
//! ## The forward
//!
//! The features, then the head:
//!
//! 1. the patch embedding cuts the image into patches, one token each; a
//!    hybrid's conv backbone runs first, and the patch embedding cuts its last
//!    map;
//! 2. the prefix tokens go before them, and the position embedding is added
//!    (over the prefix too, or the patches alone); at another size than the
//!    model's own, the table is first resampled to the images' patch grid by
//!    the tokens' rule
//!    ([`PosEmbedResample`](crate::blocks::images::patching::pos_embed_resample::PosEmbedResample));
//! 3. the transformer: a decoder stack's input norm, its pre-norm layers
//!    (attention over every token, then an MLP; layer scale on each), and its
//!    final norm; or a cross-covariance stack's blocks over the patch grid; a
//!    class-attention tail then puts its class token before the output tokens
//!    and runs its blocks and its norm (the final norm after it);
//! 4. the pool (the class token, a reduction of the patch tokens, or the mean
//!    of the class and distillation tokens), the head's norm (which replaces
//!    the final norm), and the classifier, none on a headless model; a
//!    distilled head classifies its two tokens apart and averages the logits.
//!
//! ## Parameter paths
//!
//! The paths are the model's own; each family's interop rekeys its
//! checkpoints onto them.
//!
//! | part | path |
//! |---|---|
//! | a hybrid's conv backbone | `backbone.net.*`, [`ConvNetModel`](crate::blocks::images::models::conv_net::ConvNetModel)'s |
//! | the patch embedding's conv | `patch_embed.projection`; a conv stem's `patch_embed.stem.convs.{i}.*` |
//! | the prefix tokens, the position embedding | `tokens.cls_token`, `tokens.dist_token`, `tokens.reg_token`, `tokens.pos_embed` |
//! | the transformer | `stack.*`, the stack's own (the kind is not in the path) |
//! | a class-attention tail | `class_tail.cls_token`, `class_tail.layers.{i}.*`, `class_tail.norm` |
//! | the head's norm and classifiers | `head.fc_norm`, `head.fc`, `head.fc_dist` |
//!
//! ## Discussion
//!
//! It is the one model type of the `ViT` families: a `ViT` is a
//! `VisionEncoderModel`, built from its family's policy. CLIP's input norm is
//! the transformer's input norm (`norm_pre`).
//!
//! The model has the shape of timm's `VisionTransformer`; the forward is its
//! `forward_features` and `forward_head`. A hybrid's backbone is timm's
//! `HybridEmbed`; the decoder stack's input norm is timm's `norm_pre`; the
//! class-attention tail (`CaiT`'s and `XCiT`'s) is timm's `forward_cls`; the
//! head's norm is timm's `fc_norm`. `XCiT` cuts its patches with the conv stem
//! and runs the cross-covariance stack.

mod backbone;
mod class_tail;
mod model;
mod patch_embed;
mod pool;
mod stack;

pub use backbone::*;
pub use class_tail::*;
pub use model::*;
pub use patch_embed::*;
pub use pool::*;
pub use stack::*;

#[cfg(test)]
mod tests;
