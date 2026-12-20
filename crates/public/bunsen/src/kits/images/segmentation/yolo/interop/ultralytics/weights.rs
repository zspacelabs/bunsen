//! Loading a released YOLO semantic segmenter.

use burn::tensor::Device;

use super::yolo_semantic_segmenter_rekey;
use crate::{
    blocks::images::models::dense_prediction::DensePredictionModel,
    burner::module::Rekey,
    data::{
        formats::LoadPolicy,
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::images::{
        segmentation::yolo::YoloSemanticSegmenterContractConfig,
        support::ultralytics::{
            UltralyticsYoloContract,
            load_ultralytics,
        },
    },
};

/// A released YOLO semantic segmenter's names, by
/// [`yolo_semantic_segmenter_rekey`]; its tensors load as stored, with no check
/// of their own.
impl UltralyticsYoloContract for YoloSemanticSegmenterContractConfig {
    fn try_ultralytics_rekey(&self) -> BunsenResult<Rekey> {
        yolo_semantic_segmenter_rekey(self)
    }
}

/// The model of `loaded`'s release file (its `checkpoint`), built from
/// `config`: the file's precision (float16), or wider as `policy` asks. The
/// kit's entry point over [`load_ultralytics`].
///
/// # Errors
/// As [`load_ultralytics`].
pub fn load_yolo_semantic_segmenter(
    loaded: &LoadedResourceSet,
    config: &YoloSemanticSegmenterContractConfig,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<DensePredictionModel> {
    load_ultralytics(loaded, config, device, policy)
}
