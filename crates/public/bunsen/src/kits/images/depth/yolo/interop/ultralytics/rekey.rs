//! The state-dict names.

use alloc::{
    format,
    string::String,
};

use crate::{
    burner::module::{
        Rekey,
        ToStructureConfig,
    },
    errors::BunsenResult,
    kits::images::{
        depth::yolo::YoloDepthEstimatorContractConfig,
        support::ultralytics::interop::{
            ultralytics_conv_rekey,
            ultralytics_dense_layers,
            ultralytics_layers_rekey,
        },
    },
};

/// The head's names onto the fused depth head's paths: each level's
/// projection (`proj.{i}`) onto its fusion's lateral, each refinement
/// (`refine.{i}`, the level it ends on) onto the fusion's top-down step that
/// updates that level, the output convs (`head.{0..3}`) onto its map head's
/// `pre` and its stage's transposed conv and steps, and the calibration
/// (`cal_a`, `cal_b`) onto the map head's output step's scale and shift.
fn head_rekey() -> Rekey {
    let mut rekey = Rekey::keep_rest();
    for level in 0..3 {
        rekey = rekey.mount(
            format!("proj.{level}."),
            format!("heads.0.fusion.laterals.{level}.steps.0."),
            ultralytics_conv_rekey(),
        );
    }
    // The top-down pass updates level 1 first (its step 0), then level 0.
    for level in 0..2 {
        for conv in 0..2 {
            rekey = rekey.mount(
                format!("refine.{level}.{conv}."),
                format!(
                    "heads.0.fusion.passes.0.steps.{}.fuse.steps.{conv}.",
                    1 - level
                ),
                ultralytics_conv_rekey(),
            );
        }
    }
    rekey
        .mount(
            "head.0.",
            "heads.0.heads.0.pre.steps.0.",
            ultralytics_conv_rekey(),
        )
        .rename("head.1.", "heads.0.heads.0.stages.0.resample.")
        .mount(
            "head.2.",
            "heads.0.heads.0.stages.0.refine.steps.0.",
            ultralytics_conv_rekey(),
        )
        .rename("head.3.", "heads.0.heads.0.stages.0.refine.steps.1.conv.")
        .rename("cal_a", "heads.0.heads.0.stages.0.refine.steps.2.scale")
        .rename("cal_b", "heads.0.heads.0.stages.0.refine.steps.2.shift")
}

/// A released YOLO depth estimator's state-dict names, for `config`'s
/// structure, onto a
/// [`DensePredictionModel`](crate::blocks::images::models::dense_prediction::DensePredictionModel)'s
/// paths, the batch norms' counters dropped.
///
/// The checkpoint numbers its layers in order: the backbone and the fusion's
/// two passes ([`ultralytics_dense_layers`]), then the head.
///
/// | layers | ultralytics | bunsen |
/// |---|---|---|
/// | head, laterals | `model.{n}.proj.{i}` | `heads.0.fusion.laterals.{i}.steps.0` |
/// | head, refinements | `model.{n}.refine.{i}.{j}` | `heads.0.fusion.passes.0.steps.{1 - i}.fuse.steps.{j}` |
/// | head, output | `model.{n}.head.{0,1,2,3}` | `heads.0.heads.0.pre.steps.0`, `heads.0.heads.0.stages.0.resample`, `heads.0.heads.0.stages.0.refine.steps.{0,1}` |
/// | head, calibration | `model.{n}.cal_a`, `.cal_b` | `heads.0.heads.0.stages.0.refine.steps.2.scale`, `.shift` |
///
/// # Errors
///
/// As [`YoloDepthEstimatorContractConfig::try_to_structure`].
///
/// ```rust
/// use bunsen::kits::images::{
///     depth::yolo::{
///         YoloDepthEstimatorContractConfig,
///         interop::ultralytics::yolo_depth_estimator_rekey,
///     },
///     support::yolo::{
///         YoloGeneration,
///         YoloScaleConfig,
///     },
/// };
///
/// let config = YoloDepthEstimatorContractConfig::new(
///     YoloGeneration::V26,
///     YoloScaleConfig::new(0.5, 0.25, 1024),
/// );
/// let rekey = yolo_depth_estimator_rekey(&config).unwrap();
/// assert_eq!(
///     rekey.apply("model.23.refine.0.1.bn.weight").as_deref(),
///     Some("heads.0.fusion.passes.0.steps.1.fuse.steps.1.norm.weight")
/// );
/// assert_eq!(
///     rekey.apply("model.23.cal_b").as_deref(),
///     Some("heads.0.heads.0.stages.0.refine.steps.2.shift")
/// );
/// ```
pub fn yolo_depth_estimator_rekey(
    config: &YoloDepthEstimatorContractConfig
) -> BunsenResult<Rekey> {
    let (mut layers, head) = ultralytics_dense_layers(&config.try_to_structure()?)?;
    layers.push((head, String::new(), head_rekey()));
    Ok(ultralytics_layers_rekey(layers))
}
