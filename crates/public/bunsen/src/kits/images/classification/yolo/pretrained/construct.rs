//! # Constructing a pretrained YOLO classifier

use burn::tensor::Device;

use crate::{
    blocks::images::models::conv_net::ConvNetModel,
    data::{
        formats::LoadPolicy,
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::images::{
        classification::yolo::{
            YoloClassifierContractConfig,
            interop::ultralytics::load_yolo_classifier,
            pretrained::YOLO_CLS_KIT,
        },
        support::pretrained::{
            ImageConstructConfig,
            ImageKitContract,
        },
    },
};

/// How a pretrained YOLO classifier is built: the config the model is
/// initialised from before the release file is read into it.
///
/// The kit's [`ConstructInit`](crate::data::builds::ConstructInit) hook,
/// behind [`default_yolo_cls_factory`](super::default_yolo_cls_factory). It
/// builds a [`ConvNetModel`] from the config, reads the release file into it
/// with [`load_yolo_classifier`], and reads the build's
/// [`ImageModelCard`](crate::kits::images::support::card::ImageModelCard):
/// its eval transform and labels.
///
/// The config comes from [`with_config`](Self::with_config), which wins;
/// else from the geometry the build states. Every row states one: a release
/// file carries no config bunsen reads.
pub type YoloClassifierConstructConfig = ImageConstructConfig<YoloClassifierContractConfig>;

impl ImageKitContract for YoloClassifierContractConfig {
    type Model = ConvNetModel;

    const CATALOG_CONTRACT: &'static str = super::YOLO_CLS_CATALOG_CONTRACT;
    const CONSTRUCT: &'static str = "YoloClassifierConstructConfig";
    const KIT: &'static str = YOLO_CLS_KIT;

    fn num_classes(&self) -> Option<usize> {
        Some(self.num_classes)
    }

    fn load(
        loaded: &LoadedResourceSet,
        config: &Self,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<ConvNetModel> {
        load_yolo_classifier(loaded, config, device, policy)
    }
}
