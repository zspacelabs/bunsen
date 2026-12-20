//! The state-dict names.

use alloc::{
    format,
    string::String,
    vec,
    vec::Vec,
};

use crate::{
    blocks::images::pyramid::PyramidResampleConfig,
    burner::module::{
        Rekey,
        TensorLoadRowSplit,
        ToStructureConfig,
    },
    errors::{
        BunsenResult,
        ConstraintError,
    },
    kits::images::{
        classification::vit::interop::timm::{
            vit_rekey,
            vit_row_splits,
        },
        depth::depth_anything::DepthAnythingContractConfig,
    },
};

/// One of a temporal model's four motion modules: where upstream's
/// `head.motion_modules.{i}` loads, and its width.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoDepthAnythingMotionModule {
    /// The module's frame attention's path in the dense model, its trailing
    /// dot included (`fusion.laterals.2.steps.0.`).
    pub path: String,

    /// Its channels.
    pub channels: usize,
}

/// The four motion modules of `config`'s model, in upstream's order
/// (`head.motion_modules.{0,1,2,3}`): the laterals of levels `n - 2` and
/// `n - 1` (upstream's `layer_3`, `layer_4`), then the carry of the fusion's
/// steps 0 and 1 (its `path_4`, `path_3`).
///
/// # Errors
///
/// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a
/// policy that is not [temporal](DepthAnythingContractConfig::temporal); as
/// its lowering.
pub fn video_depth_anything_motion_modules(
    config: &DepthAnythingContractConfig
) -> BunsenResult<[VideoDepthAnythingMotionModule; 4]> {
    if config.temporal.is_none() {
        return Err(ConstraintError::custom(
            "DepthAnythingContractConfig",
            "temporal",
            "None: a Video Depth Anything checkpoint is a temporal model's",
        )
        .into());
    }
    config.try_to_structure()?;
    let n = config.neck_hidden_sizes.len();
    let f = config.fusion_hidden_size;
    let lateral = |level: usize| VideoDepthAnythingMotionModule {
        path: format!("fusion.laterals.{level}.steps.0."),
        channels: config.neck_hidden_sizes[level],
    };
    let carry = |step: usize| VideoDepthAnythingMotionModule {
        path: format!("fusion.passes.0.steps.{step}.carry.steps.0."),
        channels: f,
    };
    Ok([lateral(n - 2), lateral(n - 1), carry(0), carry(1)])
}

/// The fused projections of a Video Depth Anything checkpoint, split by rows
/// before [`video_depth_anything_rekey`] reads their names: each encoder
/// block's `qkv` ([`vit_row_splits`]), and each motion module's `GEGLU`
/// `proj`, its first half the hidden values (`proj_up`), its second the gate
/// (`proj_gate`), as upstream's `hidden, gate = proj(x).chunk(2)` takes them.
pub fn video_depth_anything_row_splits() -> Vec<TensorLoadRowSplit> {
    let mut splits = vec![
        TensorLoadRowSplit::equal(
            ".ff.net.0.proj.weight",
            [".ff.net.0.proj_up.weight", ".ff.net.0.proj_gate.weight"],
        ),
        TensorLoadRowSplit::equal(
            ".ff.net.0.proj.bias",
            [".ff.net.0.proj_up.bias", ".ff.net.0.proj_gate.bias"],
        ),
    ];
    splits.extend(vit_row_splits());
    splits
}

/// Upstream's `TemporalModule` names under its `temporal_transformer.`, after
/// [`video_depth_anything_row_splits`], onto a
/// [`FrameSelfAttention`](crate::blocks::images::attention::FrameSelfAttention)'s;
/// its position tables (`pos_encoder.pe`) dropped.
///
/// | upstream | bunsen |
/// |---|---|
/// | `norm`, `proj_in`, `proj_out` | `norm`, `proj_in`, `proj_out` |
/// | `transformer_blocks.{l}` | `layers.{l}` |
/// | a block's `attention_blocks.{a}.to_q`, `to_k`, `to_v`, `to_out.0` | its `attentions.{a}.c_q`, `c_k`, `c_v`, `c_proj` |
/// | a block's `attention_blocks.{a}.pos_encoder.pe` | dropped |
/// | a block's `norms.{a}`, `ff_norm` | its `norms.{a}`, `ff_norm` |
/// | a block's `ff.net.0.proj_up`, `ff.net.0.proj_gate`, `ff.net.2` | its `ff.up_proj`, `ff.gate_proj`, `ff.down_proj` |
///
/// Anything else is kept as it is, for the load to report.
///
/// ```rust
/// use bunsen::kits::images::depth::depth_anything::interop::video_depth_anything::temporal_module_rekey;
///
/// let rekey = temporal_module_rekey();
/// assert_eq!(
///     rekey
///         .apply("transformer_blocks.0.attention_blocks.1.to_out.0.bias")
///         .as_deref(),
///     Some("layers.0.attentions.1.c_proj.bias")
/// );
/// assert_eq!(
///     rekey.apply("transformer_blocks.0.attention_blocks.1.pos_encoder.pe"),
///     None
/// );
/// ```
pub fn temporal_module_rekey() -> Rekey {
    let attention = Rekey::keep_rest()
        .mount("pos_encoder.", "", Rekey::drop_rest())
        .rename("to_q.", "c_q.")
        .rename("to_k.", "c_k.")
        .rename("to_v.", "c_v.")
        .rename("to_out.0.", "c_proj.");
    let layer = Rekey::keep_rest()
        .mount_indexed("attention_blocks.", "attentions.", attention)
        .rename("ff.net.0.proj_up.", "ff.up_proj.")
        .rename("ff.net.0.proj_gate.", "ff.gate_proj.")
        .rename("ff.net.2.", "ff.down_proj.");
    Rekey::keep_rest().mount_indexed("transformer_blocks.", "layers.", layer)
}

/// A refine block's residual conv unit's convs (`conv1`, `conv2`) onto a
/// [`MapResidual2d`](crate::blocks::maps::MapResidual2d)'s path of two
/// pre-activation convs.
fn residual_conv_unit_rekey() -> Rekey {
    Rekey::keep_rest()
        .rename("conv1.", "path.steps.0.conv.")
        .rename("conv2.", "path.steps.1.conv.")
}

/// An upstream `VideoDepthAnything`'s state-dict names, as its `.pth`
/// checkpoints write them, for `config`'s structure, after
/// [`video_depth_anything_row_splits`], onto a
/// [`DensePredictionModel`](crate::blocks::images::models::dense_prediction::DensePredictionModel)'s
/// paths, its encoder's in its canonical names: the encoder by
/// [`vit_rekey`] under `backbone.encoder.`, its mask token dropped; the
/// coarsest refine block's never-run first unit dropped.
///
/// The refine blocks count from the finest: `refinenet{k}` of `n` refines
/// level `k - 1`, and for `k < n` is the fusion pass's step `n - 1 - k`. A
/// lateral of a level with a motion module opens with it, so its conv and
/// units sit one step on (`+1` below).
///
/// | upstream | bunsen |
/// |---|---|
/// | `pretrained.mask_token` | dropped |
/// | `pretrained.*` | `backbone.encoder.*`, by [`vit_rekey`] |
/// | `head.projects.{i}` | `reassemble.levels.{i}.project.steps.0.conv` |
/// | `head.resize_layers.{i}`, a transposed conv | `reassemble.levels.{i}.resample` |
/// | `head.resize_layers.{i}`, a strided conv | `reassemble.levels.{i}.resample.steps.0.conv` |
/// | `head.scratch.layer{i+1}_rn` | `fusion.laterals.{i}.steps.{0 (+1)}.conv` |
/// | `head.scratch.refinenet{n}.resConfUnit1` | dropped (it never runs) |
/// | `head.scratch.refinenet{n}.resConfUnit2` | `fusion.laterals.{n-1}.steps.{1 (+1)}` |
/// | `head.scratch.refinenet{n}.out_conv` | `fusion.laterals.{n-1}.steps.{2 (+1)}.conv` |
/// | `head.scratch.refinenet{k}.resConfUnit1` | `fusion.laterals.{k-1}.steps.{1 (+1)}` |
/// | `head.scratch.refinenet{k}.resConfUnit2` | `fusion.passes.0.steps.{n-1-k}.fuse.steps.0` |
/// | `head.scratch.refinenet{k}.out_conv` | `fusion.passes.0.steps.{n-1-k}.fuse.steps.1.conv` |
/// | a residual unit's `conv1`, `conv2` | its `path.steps.0.conv`, `path.steps.1.conv` |
/// | `head.scratch.output_conv1` | `heads.0.stages.0.refine.steps.0.conv` |
/// | `head.scratch.output_conv2.0`, `head.scratch.output_conv2.2` | `heads.0.stages.1.refine.steps.{0,1}.conv` |
/// | `head.motion_modules.{m}.temporal_transformer` | [`video_depth_anything_motion_modules`]' `m`th path, by [`temporal_module_rekey`] |
///
/// Anything else is kept as it is, for the load to report.
///
/// # Errors
///
/// As [`video_depth_anything_motion_modules`]: a policy that is not
/// temporal, or does not lower.
///
/// ```rust
/// use bunsen::kits::images::{
///     depth::depth_anything::{
///         DepthAnythingContractConfig,
///         DepthAnythingTemporalConfig,
///         interop::video_depth_anything::video_depth_anything_rekey,
///     },
///     support::vit::ViTContractConfig,
/// };
///
/// let config = DepthAnythingContractConfig::new(
///     ViTContractConfig::new(518, 14, 384, 12, 6, 0).with_layer_scale(true),
///     vec![2, 5, 8, 11],
///     vec![48, 96, 192, 384],
///     64,
/// )
/// .with_temporal(Some(DepthAnythingTemporalConfig::new()));
/// let rekey = video_depth_anything_rekey(&config).unwrap();
/// assert_eq!(
///     rekey.apply("head.scratch.layer3_rn.weight").as_deref(),
///     Some("fusion.laterals.2.steps.1.conv.weight")
/// );
/// assert_eq!(
///     rekey
///         .apply("head.motion_modules.3.temporal_transformer.proj_in.bias")
///         .as_deref(),
///     Some("fusion.passes.0.steps.1.carry.steps.0.proj_in.bias")
/// );
/// assert_eq!(
///     rekey.apply("head.scratch.refinenet4.resConfUnit1.conv1.weight"),
///     None
/// );
/// ```
pub fn video_depth_anything_rekey(config: &DepthAnythingContractConfig) -> BunsenResult<Rekey> {
    let modules = video_depth_anything_motion_modules(config)?;
    let structure = config.try_to_structure()?;
    let n = config.neck_hidden_sizes.len();
    // Each lateral's first own step: 1 behind a motion module.
    let lateral_step = |level: usize, step: usize| {
        let opened = modules
            .iter()
            .any(|m| m.path == format!("fusion.laterals.{level}.steps.0."));
        format!(
            "fusion.laterals.{level}.steps.{}.",
            step + usize::from(opened)
        )
    };

    let mut rekey = Rekey::keep_rest()
        .mount("pretrained.mask_token", "", Rekey::drop_rest())
        .mount("pretrained.", "backbone.encoder.", vit_rekey());
    if let Some(reassemble) = &structure.reassemble {
        for (i, level) in reassemble.levels.iter().enumerate() {
            rekey = rekey.rename(
                format!("head.projects.{i}."),
                format!("reassemble.levels.{i}.project.steps.0.conv."),
            );
            let to = match &level.resample {
                None => continue,
                Some(PyramidResampleConfig::Steps(_)) => {
                    format!("reassemble.levels.{i}.resample.steps.0.conv.")
                }
                Some(_) => format!("reassemble.levels.{i}.resample."),
            };
            rekey = rekey.rename(format!("head.resize_layers.{i}."), to);
        }
    }

    let scratch = "head.scratch.";
    for level in 0..n {
        rekey = rekey.rename(
            format!("{scratch}layer{}_rn.", level + 1),
            format!("{}conv.", lateral_step(level, 0)),
        );
    }
    rekey = rekey
        .mount(
            format!("{scratch}refinenet{n}.resConfUnit1."),
            "",
            Rekey::drop_rest(),
        )
        .mount(
            format!("{scratch}refinenet{n}.resConfUnit2."),
            lateral_step(n - 1, 1),
            residual_conv_unit_rekey(),
        )
        .rename(
            format!("{scratch}refinenet{n}.out_conv."),
            format!("{}conv.", lateral_step(n - 1, 2)),
        );
    for k in 1..n {
        let step = format!("fusion.passes.0.steps.{}.fuse.", n - 1 - k);
        rekey = rekey
            .mount(
                format!("{scratch}refinenet{k}.resConfUnit1."),
                lateral_step(k - 1, 1),
                residual_conv_unit_rekey(),
            )
            .mount(
                format!("{scratch}refinenet{k}.resConfUnit2."),
                format!("{step}steps.0."),
                residual_conv_unit_rekey(),
            )
            .rename(
                format!("{scratch}refinenet{k}.out_conv."),
                format!("{step}steps.1.conv."),
            );
    }
    rekey = rekey
        .rename(
            format!("{scratch}output_conv1."),
            "heads.0.stages.0.refine.steps.0.conv.",
        )
        .rename(
            format!("{scratch}output_conv2.0."),
            "heads.0.stages.1.refine.steps.0.conv.",
        )
        .rename(
            format!("{scratch}output_conv2.2."),
            "heads.0.stages.1.refine.steps.1.conv.",
        );
    for (m, module) in modules.into_iter().enumerate() {
        rekey = rekey.mount(
            format!("head.motion_modules.{m}.temporal_transformer."),
            module.path,
            temporal_module_rekey(),
        );
    }
    Ok(rekey)
}
