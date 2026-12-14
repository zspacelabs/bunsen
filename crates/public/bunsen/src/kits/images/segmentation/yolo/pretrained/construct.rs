//! # Constructing a pretrained YOLO semantic segmenter

use burn::tensor::Device;

use crate::{
    blocks::images::models::dense_prediction::DensePredictionModel,
    data::{
        formats::LoadPolicy,
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::images::{
        segmentation::yolo::{
            YoloSemanticSegmenterContractConfig,
            interop::ultralytics::load_yolo_semantic_segmenter,
            pretrained::YOLO_SEM_KIT,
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

/// How a pretrained YOLO semantic segmenter is built: the config the model
/// is initialised from before the release file is read into it.
///
/// The kit's [`ConstructInit`](crate::data::builds::ConstructInit) hook. It
/// builds a [`DensePredictionModel`] from the config, reads the release file
/// into it with [`load_yolo_semantic_segmenter`], and reads the build's
/// [`ImageModelCard`]: its eval transform, its labels (the class names the
/// release file carries) and its segmentation data (the class-logit set).
///
/// The config comes from [`with_config`](Self::with_config), which wins;
/// else from the geometry the build states. Every row states one.
pub type YoloSemanticSegmenterConstructConfig =
    ImageConstructConfig<YoloSemanticSegmenterContractConfig>;

impl ImageKitContract for YoloSemanticSegmenterContractConfig {
    type Model = DensePredictionModel;

    const CATALOG_CONTRACT: &'static str = super::YOLO_SEM_CATALOG_CONTRACT;
    const CONSTRUCT: &'static str = "YoloSemanticSegmenterConstructConfig";
    const KIT: &'static str = YOLO_SEM_KIT;

    fn num_classes(&self) -> Option<usize> {
        Some(self.num_classes)
    }

    fn load(
        loaded: &LoadedResourceSet,
        config: &Self,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<DensePredictionModel> {
        load_yolo_semantic_segmenter(loaded, config, device, policy)
    }

    /// The segmentation data, and the labels the release file carries (its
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
        card.with_segmentation(Some(self.segmentation_card()))
            .try_with_ultralytics_names(loaded)
    }
}
