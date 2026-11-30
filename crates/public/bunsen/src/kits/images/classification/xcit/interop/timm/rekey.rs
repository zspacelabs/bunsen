//! The state-dict names.

use alloc::format;

use crate::burner::module::Rekey;

/// timm's `Xcit` names, after the vit kit's
/// [`vit_row_splits`](crate::kits::images::classification::vit::interop::timm::vit_row_splits),
/// onto a
/// [`VisionEncoderModel`](crate::blocks::transformers::models::vision_encoder::VisionEncoderModel)'s.
///
/// | timm | bunsen |
/// |---|---|
/// | `patch_embed.proj.{2i}.0`, `patch_embed.proj.{2i}.1` | `patch_embed.stem.convs.{i}.conv`, `patch_embed.stem.convs.{i}.norm` |
/// | `pos_embed.token_projection` | `tokens.fourier_pos.projection` |
/// | `blocks.{i}` | `stack.layers.{i}` |
/// | a block's `norm1`, `norm3`, `norm2` | its `attn.pre`, `local.pre`, `mlp.pre` |
/// | a block's `attn.q`, `attn.k`, `attn.v`, `attn.proj`, `attn.temperature` | its `attn.branch.c_q`, `attn.branch.c_k`, `attn.branch.c_v`, `attn.branch.c_proj`, `attn.branch.temperature` |
/// | a block's `local_mp.conv1`, `local_mp.bn`, `local_mp.conv2` | its `local.branch.conv1`, `local.branch.norm`, `local.branch.conv2` |
/// | a block's `mlp.fc1`, `mlp.fc2` | its `mlp.branch.linear1`, `mlp.branch.linear2` |
/// | a block's `gamma1`, `gamma3`, `gamma2` | its `attn.scale`, `local.scale`, `mlp.scale` |
/// | `cls_token` | `class_tail.cls_token` |
/// | `cls_attn_blocks.{j}` | `class_tail.layers.{j}` |
/// | a class block's `attn.q`, `attn.k`, `attn.v`, `attn.proj` | its `attn.c_q`, `attn.c_k`, `attn.c_v`, `attn.c_proj` |
/// | a class block's `norm1`, `norm2`, `gamma1`, `gamma2` | its `attn_norm`, `mlp_norm`, `attn_layer_scale`, `mlp_layer_scale` |
/// | a class block's `mlp.fc1`, `mlp.fc2` | its `mlp.linear1`, `mlp.linear2` |
/// | `norm` | `class_tail.norm` |
/// | `head` | `head.fc` |
///
/// The batch norms' `num_batches_tracked` are dropped (the model has no
/// such count); anything else is kept as it is, for the load to report.
///
/// ```rust
/// use bunsen::kits::images::classification::xcit::interop::timm::xcit_rekey;
///
/// assert_eq!(
///     xcit_rekey()
///         .apply("patch_embed.proj.4.1.running_var")
///         .as_deref(),
///     Some("patch_embed.stem.convs.2.norm.running_var")
/// );
/// assert_eq!(
///     xcit_rekey().apply("blocks.3.local_mp.bn.weight").as_deref(),
///     Some("stack.layers.3.local.branch.norm.weight")
/// );
/// ```
pub fn xcit_rekey() -> Rekey {
    let block = Rekey::keep_rest()
        .rename("norm1.", "attn.pre.")
        .rename("norm3.", "local.pre.")
        .rename("norm2.", "mlp.pre.")
        .rename("attn.q.", "attn.branch.c_q.")
        .rename("attn.k.", "attn.branch.c_k.")
        .rename("attn.v.", "attn.branch.c_v.")
        .rename("attn.proj.", "attn.branch.c_proj.")
        .exact("attn.temperature", "attn.branch.temperature")
        .rename("local_mp.conv1.", "local.branch.conv1.")
        .rename("local_mp.bn.", "local.branch.norm.")
        .rename("local_mp.conv2.", "local.branch.conv2.")
        .rename("mlp.fc1.", "mlp.branch.linear1.")
        .rename("mlp.fc2.", "mlp.branch.linear2.")
        .exact("gamma1", "attn.scale")
        .exact("gamma3", "local.scale")
        .exact("gamma2", "mlp.scale");
    let class_block = Rekey::keep_rest()
        .rename("norm1.", "attn_norm.")
        .rename("norm2.", "mlp_norm.")
        .rename("attn.q.", "attn.c_q.")
        .rename("attn.k.", "attn.c_k.")
        .rename("attn.v.", "attn.c_v.")
        .rename("attn.proj.", "attn.c_proj.")
        .exact("gamma1", "attn_layer_scale")
        .exact("gamma2", "mlp_layer_scale")
        .rename("mlp.fc1.", "mlp.linear1.")
        .rename("mlp.fc2.", "mlp.linear2.");
    // timm's `proj` interleaves the stem's convs with their activations: its
    // `2i`th entry is conv `i` (`.0`) and its norm (`.1`).
    let stem = (0..4).fold(
        Rekey::keep_rest().drop_suffix(".num_batches_tracked"),
        |rekey, i| {
            rekey
                .rename(
                    format!("patch_embed.proj.{}.0.", 2 * i),
                    format!("patch_embed.stem.convs.{i}.conv."),
                )
                .rename(
                    format!("patch_embed.proj.{}.1.", 2 * i),
                    format!("patch_embed.stem.convs.{i}.norm."),
                )
        },
    );
    stem.rename(
        "pos_embed.token_projection.",
        "tokens.fourier_pos.projection.",
    )
    .exact("cls_token", "class_tail.cls_token")
    .rename("norm.", "class_tail.norm.")
    .rename("head.", "head.fc.")
    .mount_indexed("blocks.", "stack.layers.", block)
    .mount_indexed("cls_attn_blocks.", "class_tail.layers.", class_block)
}
