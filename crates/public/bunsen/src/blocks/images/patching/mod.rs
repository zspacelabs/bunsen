//! # Patch embedding
//!
//! [`patch_embed::PatchEmbed`] cuts a `[batch, channels, height, width]`
//! image into square patches and embeds each one as a token: the first layer
//! of the vision transformers, plain and staged;
//! [`conv_patch_embed::ConvPatchEmbed`] embeds them through a conv stem
//! instead.
//! [`prefix_tokens::PrefixTokens`] puts a vision transformer's learnt tokens
//! before the patch tokens (class, register) and adds the learnt position
//! embedding, or a computed
//! [`fourier_position::FourierPositionEncoding`];
//! [`pos_embed_resample::PosEmbedResample`] is how the learnt embedding
//! meets another patch grid. [`patch_merge::PatchMerge`]
//! is a staged vision transformer's downsample between stages.
//!
//! ## Discussion
//!
//! The patch embedding is the first layer of the `ViT`s and of the Swin
//! Transformer, the conv-stem patch embedding and the Fourier position
//! encoding `XCiT`'s, the prefix tokens are
//! a `ViT`'s, the position resample rules `transformers`' and upstream
//! `DINOv2`'s `interpolate_pos_encoding`, and the patch merge is Swin's
//! `PatchMerging`.

pub mod conv_patch_embed;
pub mod fourier_position;
pub mod patch_embed;
pub mod patch_merge;
pub mod pos_embed_resample;
pub mod prefix_tokens;
