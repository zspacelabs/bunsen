//! The state-dict names.

use alloc::string::String;

use crate::{
    burner::module::{
        Rekey,
        ToStructureConfig,
    },
    errors::BunsenResult,
    kits::images::{
        detection::yolo::YoloDetectorContractConfig,
        support::{
            ultralytics::interop::{
                UltralyticsLayerTable,
                ultralytics_conv_rekey,
                ultralytics_dense_layers,
                ultralytics_layers_rekey,
            },
            yolo::YoloGeneration,
        },
    },
};

/// A head tower's names: its two conv blocks (`0`, `1`) and its plain conv
/// (`2`) onto the tower's steps.
fn tower_rekey() -> Rekey {
    Rekey::keep_rest()
        .mount("0.", "steps.0.", ultralytics_conv_rekey())
        .mount("1.", "steps.1.", ultralytics_conv_rekey())
        .rename("2.", "steps.2.conv.")
}

/// A depthwise head tower's names (`YOLO11`'s class towers): its two pairs
/// of a depthwise and a `1x1` conv block (`0.0`, `0.1`, `1.0`, `1.1`) and
/// its plain conv (`2`) onto the tower's steps.
fn depthwise_tower_rekey() -> Rekey {
    Rekey::keep_rest()
        .mount("0.0.", "steps.0.", ultralytics_conv_rekey())
        .mount("0.1.", "steps.1.", ultralytics_conv_rekey())
        .mount("1.0.", "steps.2.", ultralytics_conv_rekey())
        .mount("1.1.", "steps.3.", ultralytics_conv_rekey())
        .rename("2.", "steps.4.conv.")
}

/// The prototype branch's names (`proto.…`) onto the prototype head's (the
/// dense model's second): each coarser level's refine (`feat_refine.{i}`)
/// onto its collapse step's refine, the fuse and first conv (`feat_fuse`,
/// `cv1`) onto `pre`, the transposed conv (`upsample`) onto its one stage's
/// resample, the last two convs (`cv2`, `cv3`) onto that stage's steps; the
/// training-only semantic branch (`semseg`) dropped.
fn prototype_rekey() -> Rekey {
    Rekey::keep_rest()
        .mount_indexed(
            "feat_refine.",
            "heads.1.collapse.",
            Rekey::keep_rest().mount("", "refine.steps.0.", ultralytics_conv_rekey()),
        )
        .mount(
            "feat_fuse.",
            "heads.1.pre.steps.0.",
            ultralytics_conv_rekey(),
        )
        .mount("cv1.", "heads.1.pre.steps.1.", ultralytics_conv_rekey())
        .rename("upsample.", "heads.1.stages.0.resample.")
        .mount(
            "cv2.",
            "heads.1.stages.0.refine.steps.0.",
            ultralytics_conv_rekey(),
        )
        .mount(
            "cv3.",
            "heads.1.stages.0.refine.steps.1.",
            ultralytics_conv_rekey(),
        )
        .mount("semseg.", "", Rekey::drop_rest())
}

/// The head's names: the box towers (`cv2.{l}`) onto the box set's, the
/// class towers (`cv3.{l}`, depthwise from `YOLO11` on) onto the class
/// set's; `YOLO26`'s second copy (`one2one_cv2.{l}`, `one2one_cv3.{l}`) onto
/// the third and fourth sets; a segmenter's mask-coefficient towers
/// (`cv4.{l}`, `one2one_cv4.{l}`) onto the fifth and sixth, and its
/// prototype branch ([`prototype_rekey`]); the bin table (`dfl`) dropped (the
/// loader checks it first; `YOLO26` has none).
fn head_rekey(generation: YoloGeneration) -> Rekey {
    let class_tower = match generation {
        YoloGeneration::V8 => tower_rekey(),
        _ => depthwise_tower_rekey(),
    };
    Rekey::keep_rest()
        .mount_indexed("cv2.", "heads.0.sets.0.towers.", tower_rekey())
        .mount_indexed("cv3.", "heads.0.sets.1.towers.", class_tower.clone())
        .mount_indexed("one2one_cv2.", "heads.0.sets.2.towers.", tower_rekey())
        .mount_indexed("one2one_cv3.", "heads.0.sets.3.towers.", class_tower)
        .mount_indexed("cv4.", "heads.0.sets.4.towers.", tower_rekey())
        .mount_indexed("one2one_cv4.", "heads.0.sets.5.towers.", tower_rekey())
        .mount("proto.", "", prototype_rekey())
        .mount("dfl.", "", Rekey::drop_rest())
}

/// The layer index of a released YOLO detector's head, for `config`'s
/// structure: after the backbone's steps and the fusion's layers.
///
/// # Errors
///
/// As [`YoloDetectorContractConfig::try_to_structure`].
pub fn yolo_detector_head_layer(config: &YoloDetectorContractConfig) -> BunsenResult<usize> {
    Ok(layers(config)?.1)
}

/// The layer table: each layer's index, path and names; and the head's
/// index.
fn layers(config: &YoloDetectorContractConfig) -> BunsenResult<(UltralyticsLayerTable, usize)> {
    let (mut layers, head) = ultralytics_dense_layers(&config.try_to_structure()?)?;
    layers.push((head, String::new(), head_rekey(config.generation)));
    Ok((layers, head))
}

/// A released YOLO detector's state-dict names, for `config`'s structure,
/// onto a
/// [`DensePredictionModel`](crate::blocks::images::models::dense_prediction::DensePredictionModel)'s
/// paths, the batch norms' counters and the head's bin table dropped.
///
/// The checkpoint numbers its layers in order: the backbone and the fusion
/// ([`ultralytics_dense_layers`]), then the head.
///
/// | layers | ultralytics | bunsen |
/// |---|---|---|
/// | backbone | `model.{i}.…` | `backbone.stem.steps.0`, `backbone.stages.{k}.steps.{j}` |
/// | a fusion step's resample | `model.{i}.{conv,bn}` | `fusion.passes.{p}.steps.{s}.resample.steps.0` |
/// | a fusion step's fuse | `model.{i}.cv1`, `.cv2`, `.m.{u}` | `fusion.passes.{p}.steps.{s}.fuse.steps.0.…` |
/// | head | `model.{n}.cv2.{l}.{0,1,2}`, `.cv3.{l}.…` | `heads.0.sets.{0,1}.towers.{l}.steps.{0,1,2}` |
/// | head, `YOLO11`'s class towers | `model.{n}.cv3.{l}.{0.0,0.1,1.0,1.1,2}` | `heads.0.sets.1.towers.{l}.steps.{0,…,4}` |
/// | head, `YOLO26`'s second copy | `model.{n}.one2one_cv2.{l}.…`, `.one2one_cv3.{l}.…` | `heads.0.sets.{2,3}.towers.{l}.…` |
/// | head, a segmenter's mask coefficients | `model.{n}.cv4.{l}.…`, `.one2one_cv4.{l}.…` | `heads.0.sets.{4,5}.towers.{l}.…` |
/// | head, a segmenter's prototypes | `model.{n}.proto.feat_refine.{i}`, `.feat_fuse`, `.cv1`, `.upsample`, `.cv2`, `.cv3` | `heads.1.collapse.{i}.refine.steps.0`, `heads.1.pre.steps.{0,1}`, `heads.1.stages.0.resample`, `heads.1.stages.0.refine.steps.{0,1}` |
///
/// # Errors
///
/// As [`YoloDetectorContractConfig::try_to_structure`].
///
/// ```rust
/// use bunsen::{
///     data::catalog::build_geometry,
///     kits::images::detection::yolo::{
///         YoloDetectorContractConfig,
///         interop::ultralytics::yolo_detector_rekey,
///     },
/// };
///
/// let config: YoloDetectorContractConfig =
///     build_geometry("ultralytics/yolov8n")?;
/// let rekey = yolo_detector_rekey(&config)?;
/// assert_eq!(
///     rekey.apply("model.9.cv1.bn.weight").as_deref(),
///     Some("backbone.stages.3.steps.2.entry.norm.weight")
/// );
/// assert_eq!(
///     rekey.apply("model.16.conv.weight").as_deref(),
///     Some("fusion.passes.1.steps.0.resample.steps.0.conv.weight")
/// );
/// assert_eq!(
///     rekey.apply("model.22.cv3.2.2.bias").as_deref(),
///     Some("heads.0.sets.1.towers.2.steps.2.conv.bias")
/// );
/// assert_eq!(rekey.apply("model.22.dfl.conv.weight"), None);
/// # Ok::<(), bunsen::errors::BunsenError>(())
/// ```
pub fn yolo_detector_rekey(config: &YoloDetectorContractConfig) -> BunsenResult<Rekey> {
    Ok(ultralytics_layers_rekey(layers(config)?.0))
}
