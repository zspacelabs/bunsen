//! The state-dict names.

use crate::burner::module::Rekey;

/// timm's `Beit` names, after the vit kit's
/// [`vit_row_splits`](crate::kits::images::classification::vit::interop::timm::vit_row_splits),
/// onto a
/// [`VisionEncoderModel`](crate::blocks::transformers::models::vision_encoder::VisionEncoderModel)'s
/// canonical ones.
///
/// | timm | bunsen |
/// |---|---|
/// | `patch_embed.proj` | `patch_embed.projection` |
/// | `cls_token`, `pos_embed` | `tokens.cls_token`, `tokens.pos_embed` |
/// | `blocks.{i}` | `stack.layers.{i}` |
/// | a block's `norm1`, `norm2` | its `attn_norm`, `mlp_norm` |
/// | a block's `attn.q`, `attn.k`, `attn.v`, `attn.proj` | its `attn.c_q`, `attn.c_k`, `attn.c_v`, `attn.c_proj` |
/// | a block's `attn.q_bias`, `attn.v_bias` | its `attn.c_q.bias`, `attn.c_v.bias` |
/// | a block's `attn.relative_position_bias_table` | its `attn.position_bias.bias.table` |
/// | a block's `gamma_1`, `gamma_2` | its `attn_layer_scale`, `mlp_layer_scale` |
/// | a block's `mlp.fc1`, `mlp.fc2` | its `mlp.linear1`, `mlp.linear2` |
/// | `norm` | `stack.norm` |
/// | `fc_norm`, `head` | `head.fc_norm`, `head.fc` |
///
/// A block's `attn.relative_position_index`, a constant the model computes,
/// is dropped. Anything else is kept as it is, for the load to report.
///
/// ```rust
/// use bunsen::kits::images::classification::beit::interop::timm::beit_rekey;
///
/// assert_eq!(
///     beit_rekey().apply("blocks.3.gamma_1").as_deref(),
///     Some("stack.layers.3.attn_layer_scale")
/// );
/// ```
pub fn beit_rekey() -> Rekey {
    let block = Rekey::keep_rest()
        .drop_suffix("attn.relative_position_index")
        .rename("norm1.", "attn_norm.")
        .rename("norm2.", "mlp_norm.")
        .exact("attn.q_bias", "attn.c_q.bias")
        .exact("attn.v_bias", "attn.c_v.bias")
        .exact(
            "attn.relative_position_bias_table",
            "attn.position_bias.bias.table",
        )
        .rename("attn.q.", "attn.c_q.")
        .rename("attn.k.", "attn.c_k.")
        .rename("attn.v.", "attn.c_v.")
        .rename("attn.proj.", "attn.c_proj.")
        .exact("gamma_1", "attn_layer_scale")
        .exact("gamma_2", "mlp_layer_scale")
        .rename("mlp.fc1.", "mlp.linear1.")
        .rename("mlp.fc2.", "mlp.linear2.");
    Rekey::keep_rest()
        .rename("patch_embed.proj.", "patch_embed.projection.")
        .exact("cls_token", "tokens.cls_token")
        .exact("pos_embed", "tokens.pos_embed")
        .rename("fc_norm.", "head.fc_norm.")
        .rename("norm.", "stack.norm.")
        .rename("head.", "head.fc.")
        .mount_indexed("blocks.", "stack.layers.", block)
}
