//! The state-dict names.

use crate::burner::module::Rekey;

/// timm's `Cait` names, after the vit kit's
/// [`vit_row_splits`](crate::kits::images::classification::vit::interop::timm::vit_row_splits),
/// onto a
/// [`VisionEncoderModel`](crate::blocks::transformers::models::vision_encoder::VisionEncoderModel)'s
/// canonical ones.
///
/// | timm | bunsen |
/// |---|---|
/// | `patch_embed.proj` | `patch_embed.projection` |
/// | `pos_embed` | `tokens.pos_embed` |
/// | `blocks.{i}` | `stack.layers.{i}` |
/// | a block's `attn.q`, `attn.k`, `attn.v`, `attn.proj` | its `attn.c_q`, `attn.c_k`, `attn.c_v`, `attn.c_proj` |
/// | a block's `attn.proj_l`, `attn.proj_w` | its `attn.talking_heads.proj_l`, `attn.talking_heads.proj_w` |
/// | `cls_token` | `class_tail.cls_token` |
/// | `blocks_token_only.{j}` | `class_tail.layers.{j}` |
/// | a class block's `attn.q`, `attn.k`, `attn.v`, `attn.proj` | its `attn.c_q`, `attn.c_k`, `attn.c_v`, `attn.c_proj` |
/// | either block's `norm1`, `norm2` | its `attn_norm`, `mlp_norm` |
/// | either block's `gamma_1`, `gamma_2` | its `attn_layer_scale`, `mlp_layer_scale` |
/// | either block's `mlp.fc1`, `mlp.fc2` | its `mlp.linear1`, `mlp.linear2` |
/// | `norm` | `class_tail.norm` |
/// | `head` | `head.fc` |
///
/// Anything else is kept as it is, for the load to report.
///
/// ```rust
/// use bunsen::kits::images::classification::cait::interop::timm::cait_rekey;
///
/// assert_eq!(
///     cait_rekey().apply("blocks.3.attn.proj_l.weight").as_deref(),
///     Some("stack.layers.3.attn.talking_heads.proj_l.weight")
/// );
/// assert_eq!(
///     cait_rekey().apply("blocks_token_only.1.gamma_2").as_deref(),
///     Some("class_tail.layers.1.mlp_layer_scale")
/// );
/// ```
pub fn cait_rekey() -> Rekey {
    let block = |talking_heads: bool| {
        let rekey = Rekey::keep_rest()
            .rename("norm1.", "attn_norm.")
            .rename("norm2.", "mlp_norm.")
            .rename("attn.q.", "attn.c_q.")
            .rename("attn.k.", "attn.c_k.")
            .rename("attn.v.", "attn.c_v.")
            .rename("attn.proj.", "attn.c_proj.");
        let rekey = match talking_heads {
            true => rekey
                .rename("attn.proj_l.", "attn.talking_heads.proj_l.")
                .rename("attn.proj_w.", "attn.talking_heads.proj_w."),
            false => rekey,
        };
        rekey
            .exact("gamma_1", "attn_layer_scale")
            .exact("gamma_2", "mlp_layer_scale")
            .rename("mlp.fc1.", "mlp.linear1.")
            .rename("mlp.fc2.", "mlp.linear2.")
    };
    Rekey::keep_rest()
        .rename("patch_embed.proj.", "patch_embed.projection.")
        .exact("pos_embed", "tokens.pos_embed")
        .exact("cls_token", "class_tail.cls_token")
        .rename("norm.", "class_tail.norm.")
        .rename("head.", "head.fc.")
        .mount_indexed("blocks.", "stack.layers.", block(true))
        .mount_indexed("blocks_token_only.", "class_tail.layers.", block(false))
}
