//! Loading a released YOLO classifier.

use burn::tensor::Device;

use super::yolo_classifier_rekey;
use crate::{
    blocks::images::models::conv_net::ConvNetModel,
    burner::module::Rekey,
    data::{
        formats::LoadPolicy,
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::images::{
        classification::yolo::YoloClassifierContractConfig,
        support::ultralytics::{
            UltralyticsYoloContract,
            load_ultralytics,
        },
    },
};

/// A released YOLO classifier's names, by [`yolo_classifier_rekey`]; its
/// tensors load as stored, with no check of their own.
impl UltralyticsYoloContract for YoloClassifierContractConfig {
    fn try_ultralytics_rekey(&self) -> BunsenResult<Rekey> {
        yolo_classifier_rekey(self)
    }
}

/// The model of `loaded`'s release file (its `checkpoint`), built from
/// `config`: the file's precision (float16), or wider as `policy` asks. The
/// kit's entry point over [`load_ultralytics`].
///
/// # Errors
/// As [`load_ultralytics`].
pub fn load_yolo_classifier(
    loaded: &LoadedResourceSet,
    config: &YoloClassifierContractConfig,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<ConvNetModel> {
    load_ultralytics(loaded, config, device, policy)
}
