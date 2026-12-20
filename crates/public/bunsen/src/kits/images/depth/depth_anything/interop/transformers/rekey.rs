//! The state-dict names.

use alloc::format;

use crate::{
    blocks::images::pyramid::PyramidResampleConfig,
    burner::module::{
        Rekey,
        ToStructureConfig,
    },
    errors::BunsenResult,
    kits::images::depth::depth_anything::DepthAnythingContractConfig,
};

/// A `transformers` `Dinov2Model`'s (or `Dinov2Backbone`'s) state-dict names,
/// as the Hub's checkpoints write them, onto a
/// [`VisionEncoderModel`](crate::blocks::transformers::models::vision_encoder::VisionEncoderModel)'s
/// canonical ones (the names [`vit_rekey`](crate::kits::images::classification::vit::interop::timm::vit_rekey)
/// maps timm's onto). The mask token, which only masked pretraining reads,
/// is dropped.
///
/// | transformers | bunsen |
/// |---|---|
/// | `embeddings.cls_token`, `embeddings.position_embeddings` | `tokens.cls_token`, `tokens.pos_embed` |
/// | `embeddings.mask_token` | dropped |
/// | `embeddings.patch_embeddings.projection` | `patch_embed.projection` |
/// | `encoder.layer.{i}` | `stack.layers.{i}` |
/// | a layer's `norm1`, `norm2` | its `attn_norm`, `mlp_norm` |
/// | a layer's `attention.attention.{query,key,value}`, `attention.output.dense` | its `attn.c_q`, `attn.c_k`, `attn.c_v`, `attn.c_proj` |
/// | a layer's `layer_scale1.lambda1`, `layer_scale2.lambda1` | its `attn_layer_scale`, `mlp_layer_scale` |
/// | a layer's `mlp.fc1`, `mlp.fc2` | its `mlp.linear1`, `mlp.linear2` |
/// | `layernorm` | `stack.norm` |
///
/// Anything else is kept as it is, for the load to report.
///
/// ```rust
/// use bunsen::kits::images::depth::depth_anything::interop::transformers::dinov2_rekey;
///
/// assert_eq!(
///     dinov2_rekey()
///         .apply("encoder.layer.3.attention.output.dense.weight")
///         .as_deref(),
///     Some("stack.layers.3.attn.c_proj.weight")
/// );
/// assert_eq!(dinov2_rekey().apply("embeddings.mask_token"), None);
/// ```
pub fn dinov2_rekey() -> Rekey {
    let layer = Rekey::keep_rest()
        .rename("norm1.", "attn_norm.")
        .rename("norm2.", "mlp_norm.")
        .rename("attention.attention.query.", "attn.c_q.")
        .rename("attention.attention.key.", "attn.c_k.")
        .rename("attention.attention.value.", "attn.c_v.")
        .rename("attention.output.dense.", "attn.c_proj.")
        .exact("layer_scale1.lambda1", "attn_layer_scale")
        .exact("layer_scale2.lambda1", "mlp_layer_scale")
        .rename("mlp.fc1.", "mlp.linear1.")
        .rename("mlp.fc2.", "mlp.linear2.");
    Rekey::keep_rest()
        .mount("embeddings.mask_token", "", Rekey::drop_rest())
        .exact("embeddings.cls_token", "tokens.cls_token")
        .exact("embeddings.position_embeddings", "tokens.pos_embed")
        .rename(
            "embeddings.patch_embeddings.projection.",
            "patch_embed.projection.",
        )
        .rename("layernorm.", "stack.norm.")
        .mount_indexed("encoder.layer.", "stack.layers.", layer)
}

/// A residual conv unit's convs (`convolution1`, `convolution2`) onto a
/// [`MapResidual2d`](crate::blocks::maps::MapResidual2d)'s path of two
/// pre-activation convs.
fn residual_conv_unit_rekey() -> Rekey {
    Rekey::keep_rest()
        .rename("convolution1.", "path.steps.0.conv.")
        .rename("convolution2.", "path.steps.1.conv.")
}

/// A `transformers` `DepthAnythingForDepthEstimation`'s state-dict names, as
/// the Hub's `-hf` checkpoints write them, for `config`'s structure, onto a
/// [`DensePredictionModel`](crate::blocks::images::models::dense_prediction::DensePredictionModel)'s
/// paths, its encoder's in its canonical names: the backbone by
/// [`dinov2_rekey`] under `backbone.encoder.`, the never-run first unit of
/// the coarsest fusion layer dropped.
///
/// The fusion layers count from the coarsest: layer `j` of `n` refines level
/// `n - 1 - j`, and for `j > 0` is the pass's step `j - 1`.
///
/// | transformers | bunsen |
/// |---|---|
/// | `backbone.*` | `backbone.encoder.*`, by [`dinov2_rekey`] |
/// | `neck.reassemble_stage.layers.{i}.projection` | `reassemble.levels.{i}.project.steps.0.conv` |
/// | `neck.reassemble_stage.layers.{i}.resize`, a factor above 1 (a transposed conv) | `reassemble.levels.{i}.resample` |
/// | `neck.reassemble_stage.layers.{i}.resize`, a factor below 1 (a strided conv) | `reassemble.levels.{i}.resample.steps.0.conv` |
/// | `neck.convs.{i}` | `fusion.laterals.{i}.steps.0.conv` |
/// | `neck.fusion_stage.layers.0.residual_layer1` | dropped (it never runs) |
/// | `neck.fusion_stage.layers.0.residual_layer2` | `fusion.laterals.{n-1}.steps.1` |
/// | `neck.fusion_stage.layers.0.projection` | `fusion.laterals.{n-1}.steps.2.conv` |
/// | `neck.fusion_stage.layers.{j}.residual_layer1` | `fusion.laterals.{n-1-j}.steps.1` |
/// | `neck.fusion_stage.layers.{j}.residual_layer2` | `fusion.passes.0.steps.{j-1}.fuse.steps.0` |
/// | `neck.fusion_stage.layers.{j}.projection` | `fusion.passes.0.steps.{j-1}.fuse.steps.1.conv` |
/// | a residual unit's `convolution1`, `convolution2` | its `path.steps.0.conv`, `path.steps.1.conv` |
/// | `head.conv1` | `heads.0.stages.0.refine.steps.0.conv` |
/// | `head.conv2`, `head.conv3` | `heads.0.stages.1.refine.steps.{0,1}.conv` |
///
/// Anything else is kept as it is, for the load to report.
///
/// # Errors
///
/// As [`DepthAnythingContractConfig`]'s lowering, which places each level's
/// resample.
///
/// ```rust
/// use bunsen::kits::images::{
///     depth::depth_anything::{
///         DepthAnythingContractConfig,
///         interop::transformers::depth_anything_rekey,
///     },
///     support::vit::ViTContractConfig,
/// };
///
/// let config = DepthAnythingContractConfig::new(
///     ViTContractConfig::new(518, 14, 384, 12, 6, 0).with_layer_scale(true),
///     vec![2, 5, 8, 11],
///     vec![48, 96, 192, 384],
///     64,
/// );
/// let rekey = depth_anything_rekey(&config).unwrap();
/// assert_eq!(
///     rekey
///         .apply("neck.reassemble_stage.layers.3.resize.weight")
///         .as_deref(),
///     Some("reassemble.levels.3.resample.steps.0.conv.weight")
/// );
/// assert_eq!(
///     rekey
///         .apply(
///             "neck.fusion_stage.layers.1.residual_layer2.convolution2.bias"
///         )
///         .as_deref(),
///     Some("fusion.passes.0.steps.0.fuse.steps.0.path.steps.1.conv.bias")
/// );
/// assert_eq!(
///     rekey.apply(
///         "neck.fusion_stage.layers.0.residual_layer1.convolution1.weight"
///     ),
///     None
/// );
/// ```
pub fn depth_anything_rekey(config: &DepthAnythingContractConfig) -> BunsenResult<Rekey> {
    let structure = config.try_to_structure()?;
    let n = config.neck_hidden_sizes.len();
    let mut rekey = Rekey::keep_rest().mount("backbone.", "backbone.encoder.", dinov2_rekey());
    if let Some(reassemble) = &structure.reassemble {
        for (i, level) in reassemble.levels.iter().enumerate() {
            let from = format!("neck.reassemble_stage.layers.{i}.");
            rekey = rekey.rename(
                format!("{from}projection."),
                format!("reassemble.levels.{i}.project.steps.0.conv."),
            );
            let to = match &level.resample {
                None => continue,
                Some(PyramidResampleConfig::Steps(_)) => {
                    format!("reassemble.levels.{i}.resample.steps.0.conv.")
                }
                Some(_) => format!("reassemble.levels.{i}.resample."),
            };
            rekey = rekey.rename(format!("{from}resize."), to);
        }
    }
    let fusion = "neck.fusion_stage.layers.";
    rekey = rekey
        .mount(
            format!("{fusion}0.residual_layer1."),
            "",
            Rekey::drop_rest(),
        )
        .mount(
            format!("{fusion}0.residual_layer2."),
            format!("fusion.laterals.{}.steps.1.", n - 1),
            residual_conv_unit_rekey(),
        )
        .rename(
            format!("{fusion}0.projection."),
            format!("fusion.laterals.{}.steps.2.conv.", n - 1),
        );
    for j in 1..n {
        let step = format!("fusion.passes.0.steps.{}.fuse.", j - 1);
        rekey = rekey
            .mount(
                format!("{fusion}{j}.residual_layer1."),
                format!("fusion.laterals.{}.steps.1.", n - 1 - j),
                residual_conv_unit_rekey(),
            )
            .mount(
                format!("{fusion}{j}.residual_layer2."),
                format!("{step}steps.0."),
                residual_conv_unit_rekey(),
            )
            .rename(
                format!("{fusion}{j}.projection."),
                format!("{step}steps.1.conv."),
            );
    }
    Ok(rekey
        .mount_indexed(
            "neck.convs.",
            "fusion.laterals.",
            Rekey::keep_rest().rename("", "steps.0.conv."),
        )
        .rename("head.conv1.", "heads.0.stages.0.refine.steps.0.conv.")
        .rename("head.conv2.", "heads.0.stages.1.refine.steps.0.conv.")
        .rename("head.conv3.", "heads.0.stages.1.refine.steps.1.conv."))
}
