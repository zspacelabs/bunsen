//! The state-dict names.

use alloc::{
    format,
    string::{
        String,
        ToString,
    },
    vec,
};

use crate::{
    burner::module::Rekey,
    errors::BunsenResult,
    kits::images::{
        classification::yolo::YoloClassifierContractConfig,
        support::ultralytics::interop::{
            ultralytics_conv_rekey,
            ultralytics_layers_rekey,
            ultralytics_step_rekey,
        },
    },
};

/// The classifier head's names: its conv (`conv`) onto the pre-pool conv,
/// its `linear` onto the head's `fc`.
fn head_rekey() -> Rekey {
    Rekey::keep_rest()
        .mount("conv.", "pre_pool.steps.0.", ultralytics_conv_rekey())
        .rename("linear.", "head.fc.")
}

/// A released YOLO classifier's state-dict names, for `config`'s
/// structure, onto a
/// [`ConvNetModel`](crate::blocks::images::models::conv_net::ConvNetModel)'s
/// paths, the batch norms' counters dropped.
///
/// The checkpoint numbers its layers in order: layer 0 is the stem's conv;
/// then each stage's steps, in turn (its strided conv, its cross-stage block,
/// and in `YOLO11`'s last stage the attention aggregation); then the head.
///
/// | layer | ultralytics | bunsen |
/// |---|---|---|
/// | 0 | `model.0.{conv,bn}` | `stem.steps.0.{conv,norm}` |
/// | a stage's step `j` | `model.{i}.{conv,bn}` (a conv) | `stages.{k}.steps.{j}.{conv,norm}` |
/// | | `model.{i}.cv1`, `.cv2` (an aggregation) | `stages.{k}.steps.{j}.entry`, `.fuse` |
/// | | `model.{i}.m.{u}.cv1`, `.cv2` (a pair) | `….chain.steps.{u}.path.steps.{0,1}` |
/// | | `model.{i}.m.{u}.cv1`, `.cv2`, `.cv3` (nested) | `….chain.steps.{u}.entry.{chain,bypass}`, `.fuse` |
/// | | `model.{i}.m.{a}.attn.{qkv,pe,proj}` | `….chain.steps.{2a}.path.steps.0.{qkv,positional,projection}` |
/// | | `model.{i}.m.{a}.ffn.{0,1}` | `….chain.steps.{2a+1}.path.steps.{0,1}` |
/// | last | `model.{n}.conv`, `model.{n}.linear` | `pre_pool.steps.0`, `head.fc` |
///
/// # Errors
///
/// As [`YoloClassifierContractConfig::try_to_conv_net`].
///
/// ```rust
/// use bunsen::{
///     data::catalog::build_geometry,
///     kits::images::classification::yolo::{
///         YoloClassifierContractConfig,
///         interop::ultralytics::yolo_classifier_rekey,
///     },
/// };
///
/// let config: YoloClassifierContractConfig =
///     build_geometry("ultralytics/yolov8n-cls")?;
/// let rekey = yolo_classifier_rekey(&config)?;
/// assert_eq!(
///     rekey.apply("model.4.m.1.cv2.bn.running_mean").as_deref(),
///     Some("stages.1.steps.1.chain.steps.1.path.steps.1.norm.running_mean")
/// );
/// assert_eq!(
///     rekey.apply("model.9.linear.weight").as_deref(),
///     Some("head.fc.weight")
/// );
/// # Ok::<(), bunsen::errors::BunsenError>(())
/// ```
pub fn yolo_classifier_rekey(config: &YoloClassifierContractConfig) -> BunsenResult<Rekey> {
    let structure = config.try_to_conv_net()?;
    let mut layers = vec![(0, "stem.steps.0.".to_string(), ultralytics_conv_rekey())];
    for (k, stage) in structure.stages.iter().enumerate() {
        for (j, step) in stage.steps.iter().enumerate() {
            layers.push((
                layers.len(),
                format!("stages.{k}.steps.{j}."),
                ultralytics_step_rekey(step),
            ));
        }
    }
    layers.push((layers.len(), String::new(), head_rekey()));
    Ok(ultralytics_layers_rekey(layers))
}
