//! # Constructing a pretrained YOLO detector

use burn::tensor::Device;

use crate::{
    blocks::images::models::dense_prediction::DensePredictionModel,
    data::{
        formats::LoadPolicy,
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::images::{
        detection::yolo::{
            YoloDetectorContractConfig,
            interop::ultralytics::load_yolo_detector,
            pretrained::YOLO_DET_KIT,
        },
        support::{
            card::ImageModelCard,
            pretrained::{
                ImageConstructConfig,
                ImageKitContract,
            },
        },
    },
};

/// How a pretrained YOLO detector is built: the config the model is
/// initialised from before the release file is read into it.
///
/// The kit's [`ConstructInit`](crate::data::builds::ConstructInit) hook,
/// behind [`default_yolo_det_factory`](super::default_yolo_det_factory). It
/// builds a [`DensePredictionModel`] from the config, reads the release file
/// into it with [`load_yolo_detector`], and reads the build's
/// [`ImageModelCard`]: its eval transform, its labels (the class names the
/// release file carries) and its detection decode (the box and class sets, the
/// config's bins, and the reference's default selection).
///
/// The config comes from [`with_config`](Self::with_config), which wins;
/// else from the geometry the build states. Every row states one.
pub type YoloDetectorConstructConfig = ImageConstructConfig<YoloDetectorContractConfig>;

impl ImageKitContract for YoloDetectorContractConfig {
    type Model = DensePredictionModel;

    const CATALOG_CONTRACT: &'static str = super::YOLO_DET_CATALOG_CONTRACT;
    const CONSTRUCT: &'static str = "YoloDetectorConstructConfig";
    const KIT: &'static str = YOLO_DET_KIT;

    fn num_classes(&self) -> Option<usize> {
        Some(self.num_classes)
    }

    fn load(
        loaded: &LoadedResourceSet,
        config: &Self,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<DensePredictionModel> {
        load_yolo_detector(loaded, config, device, policy)
    }

    /// The detection decode, and the labels the release file carries (its
    /// model's class names), unless the build binds labels of its own.
    ///
    /// # Errors
    /// As [`ImageModelCard::try_with_ultralytics_names`], for a release file
    /// whose names do not read.
    fn finish_card(
        &self,
        card: ImageModelCard,
        loaded: &LoadedResourceSet,
    ) -> BunsenResult<ImageModelCard> {
        card.with_detection(Some(self.detection_card()))
            .try_with_ultralytics_names(loaded)
    }
}
