//! The state-dict names.

use alloc::string::String;

use crate::{
    burner::module::{
        Rekey,
        ToStructureConfig,
    },
    errors::BunsenResult,
    kits::images::{
        segmentation::yolo::YoloSemanticSegmenterContractConfig,
        support::ultralytics::interop::{
            ultralytics_conv_rekey,
            ultralytics_dense_layers,
            ultralytics_layers_rekey,
        },
    },
};

/// The head's names: the classifier's conv block (`classifier.0`) and plain
/// conv (`classifier.1`) onto the class head's `pre` steps; the
/// training-only auxiliary head (`aux_head`) dropped.
fn head_rekey() -> Rekey {
    Rekey::keep_rest()
        .mount(
            "classifier.0.",
            "heads.0.pre.steps.0.",
            ultralytics_conv_rekey(),
        )
        .rename("classifier.1.", "heads.0.pre.steps.1.conv.")
        .mount("aux_head.", "", Rekey::drop_rest())
}

/// A released YOLO semantic segmenter's state-dict names, for `config`'s
/// structure, onto a
/// [`DensePredictionModel`](crate::blocks::images::models::dense_prediction::DensePredictionModel)'s
/// paths, the batch norms' counters and the auxiliary head dropped.
///
/// The checkpoint numbers its layers in order: the backbone and the fusion's
/// one pass
/// ([`ultralytics_dense_layers`]), then the head.
///
/// | layers | ultralytics | bunsen |
/// |---|---|---|
/// | head | `model.{n}.classifier.{0,1}` | `heads.0.pre.steps.{0,1}` |
/// | head, training only | `model.{n}.aux_head.…` | dropped |
///
/// # Errors
///
/// As [`YoloSemanticSegmenterContractConfig::try_to_structure`].
///
/// ```rust
/// use bunsen::kits::images::{
///     segmentation::yolo::{
///         YoloSemanticSegmenterContractConfig,
///         interop::ultralytics::yolo_semantic_segmenter_rekey,
///     },
///     support::ultralytics::{
///         YoloGeneration,
///         YoloScaleConfig,
///     },
/// };
///
/// let config = YoloSemanticSegmenterContractConfig::new(
///     YoloGeneration::V26,
///     YoloScaleConfig::new(0.5, 0.25, 1024),
/// );
/// let rekey = yolo_semantic_segmenter_rekey(&config).unwrap();
/// assert_eq!(
///     rekey.apply("model.16.cv1.bn.bias").as_deref(),
///     Some("fusion.passes.0.steps.1.fuse.steps.0.entry.norm.bias")
/// );
/// assert_eq!(
///     rekey.apply("model.17.classifier.1.weight").as_deref(),
///     Some("heads.0.pre.steps.1.conv.weight")
/// );
/// assert_eq!(rekey.apply("model.17.aux_head.1.bias"), None);
/// ```
pub fn yolo_semantic_segmenter_rekey(
    config: &YoloSemanticSegmenterContractConfig
) -> BunsenResult<Rekey> {
    let (mut layers, head) = ultralytics_dense_layers(&config.try_to_structure()?)?;
    layers.push((head, String::new(), head_rekey()));
    Ok(ultralytics_layers_rekey(layers))
}
