//! The state-dict names.

use alloc::{
    format,
    vec,
    vec::Vec,
};

use crate::{
    burner::module::Rekey,
    kits::images::{
        classification::yolo::{
            YoloClassifierContractConfig,
            YoloGeneration,
        },
        support::ultralytics::interop::{
            ultralytics_conv_rekey,
            ultralytics_layers_rekey,
        },
    },
};

/// A cross-stage aggregation's names: its entry conv (`cv1`) onto the
/// entry, its fuse conv (`cv2`) onto the fuse, and each residual pair
/// (`m.{j}`, its convs `cv1` and `cv2`) onto the chain's step `j`'s path.
fn aggregation_rekey() -> Rekey {
    let pair = Rekey::keep_rest()
        .mount("cv1.", "path.steps.0.", ultralytics_conv_rekey())
        .mount("cv2.", "path.steps.1.", ultralytics_conv_rekey());
    Rekey::keep_rest()
        .mount("cv1.", "entry.", ultralytics_conv_rekey())
        .mount("cv2.", "fuse.", ultralytics_conv_rekey())
        .mount_indexed("m.", "chain.steps.", pair)
}

/// The classifier head's names: its conv (`conv`) onto the pre-pool conv,
/// its `linear` onto the head's `fc`.
fn head_rekey() -> Rekey {
    Rekey::keep_rest()
        .mount("conv.", "pre_pool.steps.0.", ultralytics_conv_rekey())
        .rename("linear.", "head.fc.")
}

/// A released YOLO classifier's state-dict names, for `config`'s
/// generation, onto a
/// [`ConvNetModel`](crate::blocks::images::models::conv_net::ConvNetModel)'s
/// paths, the batch norms' counters dropped.
///
/// | layer | ultralytics | bunsen |
/// |---|---|---|
/// | 0 | `model.0.{conv,bn}` | `stem.steps.0.{conv,norm}` |
/// | `2k + 1` | `model.{2k+1}.{conv,bn}` | `stages.{k}.steps.0.{conv,norm}` |
/// | `2k + 2` | `model.{2k+2}.cv1`, `.cv2` | `stages.{k}.steps.1.entry`, `.fuse` |
/// | | `model.{2k+2}.m.{j}.cv1`, `.cv2` | `stages.{k}.steps.1.chain.steps.{j}.path.steps.{0,1}` |
/// | 9 | `model.9.conv`, `model.9.linear` | `pre_pool.steps.0`, `head.fc` |
///
/// ```rust
/// use bunsen::kits::images::classification::yolo::{
///     YoloClassifierContractConfig,
///     interop::ultralytics::yolo_classifier_rekey,
/// };
///
/// let rekey =
///     yolo_classifier_rekey(&YoloClassifierContractConfig::yolov8n_cls());
/// assert_eq!(
///     rekey.apply("model.4.m.1.cv2.bn.running_mean").as_deref(),
///     Some("stages.1.steps.1.chain.steps.1.path.steps.1.norm.running_mean")
/// );
/// assert_eq!(
///     rekey.apply("model.9.linear.weight").as_deref(),
///     Some("head.fc.weight")
/// );
/// ```
pub fn yolo_classifier_rekey(config: &YoloClassifierContractConfig) -> Rekey {
    match config.generation {
        YoloGeneration::V8 => {
            let mut layers: Vec<_> = vec![(0, "stem.steps.0.".into(), ultralytics_conv_rekey())];
            for k in 0..4 {
                layers.push((
                    2 * k + 1,
                    format!("stages.{k}.steps.0."),
                    ultralytics_conv_rekey(),
                ));
                layers.push((
                    2 * k + 2,
                    format!("stages.{k}.steps.1."),
                    aggregation_rekey(),
                ));
            }
            layers.push((9, "".into(), head_rekey()));
            ultralytics_layers_rekey(layers)
        }
    }
}
