//! Loading a released YOLO depth estimator.

use burn::tensor::Device;

use super::yolo_depth_estimator_rekey;
use crate::{
    blocks::images::models::dense_prediction::DensePredictionModel,
    burner::module::Rekey,
    data::{
        formats::LoadPolicy,
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::images::{
        depth::yolo::YoloDepthEstimatorContractConfig,
        support::ultralytics::{
            UltralyticsYoloContract,
            load_ultralytics,
        },
    },
};

/// A released YOLO depth estimator's names, by [`yolo_depth_estimator_rekey`];
/// its tensors load as stored, with no check of their own.
impl UltralyticsYoloContract for YoloDepthEstimatorContractConfig {
    fn try_ultralytics_rekey(&self) -> BunsenResult<Rekey> {
        yolo_depth_estimator_rekey(self)
    }
}

/// The model of `loaded`'s release file (its `checkpoint`), built from
/// `config`: the file's precision (float16), or wider as `policy` asks. The
/// kit's entry point over [`load_ultralytics`].
///
/// # Errors
/// As [`load_ultralytics`].
pub fn load_yolo_depth_estimator(
    loaded: &LoadedResourceSet,
    config: &YoloDepthEstimatorContractConfig,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<DensePredictionModel> {
    load_ultralytics(loaded, config, device, policy)
}
