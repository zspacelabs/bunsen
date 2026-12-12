//! # Constructing a pretrained YOLO depth estimator

use burn::tensor::Device;

use crate::{
    blocks::images::models::dense_prediction::DensePredictionModel,
    data::{
        formats::LoadPolicy,
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::images::{
        depth::yolo::{
            YoloDepthEstimatorContractConfig,
            interop::ultralytics::load_yolo_depth_estimator,
            pretrained::YOLO_DEPTH_KIT,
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

/// How a pretrained YOLO depth estimator is built: the config the model is
/// initialised from before the release file is read into it.
///
/// The kit's [`ConstructInit`](crate::data::builds::ConstructInit) hook. It
/// builds a [`DensePredictionModel`] from the config, reads the release file
/// into it with [`load_yolo_depth_estimator`], and reads the build's
/// [`ImageModelCard`]: its eval transform and its depth data (the depth set
/// and its resize). A depth map has no labels.
///
/// The config comes from [`with_config`](Self::with_config), which wins;
/// else from the geometry the build states. Every row states one.
pub type YoloDepthEstimatorConstructConfig = ImageConstructConfig<YoloDepthEstimatorContractConfig>;

impl ImageKitContract for YoloDepthEstimatorContractConfig {
    type Model = DensePredictionModel;

    const CATALOG_CONTRACT: &'static str = super::YOLO_DEPTH_CATALOG_CONTRACT;
    const CONSTRUCT: &'static str = "YoloDepthEstimatorConstructConfig";
    const KIT: &'static str = YOLO_DEPTH_KIT;

    /// None: a depth map has no class head.
    fn num_classes(&self) -> Option<usize> {
        None
    }

    fn load(
        loaded: &LoadedResourceSet,
        config: &Self,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<DensePredictionModel> {
        load_yolo_depth_estimator(loaded, config, device, policy)
    }

    /// The depth data.
    fn finish_card(
        &self,
        card: ImageModelCard,
        _loaded: &LoadedResourceSet,
    ) -> BunsenResult<ImageModelCard> {
        Ok(card.with_depth(Some(self.depth_card())))
    }
}
