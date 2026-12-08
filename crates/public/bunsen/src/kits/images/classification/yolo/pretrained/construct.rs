//! # Constructing a pretrained YOLO classifier

use burn::tensor::Device;

use crate::{
    blocks::images::models::conv_net::ConvNetModel,
    data::{
        formats::LoadPolicy,
        resources::LoadedResourceSet,
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::images::{
        classification::yolo::{
            YoloClassifierContractConfig,
            interop::ultralytics::load_yolo_classifier,
            pretrained::YOLO_CLS_KIT,
        },
        support::{
            pretrained::{
                TimmConstructConfig,
                TimmImageContract,
            },
            timm::interop::TimmModelConfigMirror,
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
pub type YoloClassifierConstructConfig = TimmConstructConfig<YoloClassifierContractConfig>;

impl TimmImageContract for YoloClassifierContractConfig {
    type Model = ConvNetModel;

    const CONSTRUCT: &'static str = "YoloClassifierConstructConfig";
    const KIT: &'static str = YOLO_CLS_KIT;

    fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// No timm hub repo holds a YOLO classifier.
    ///
    /// # Errors
    /// Always [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported).
    fn from_timm_config(config: &TimmModelConfigMirror) -> BunsenResult<Self> {
        Err(BunsenError::unsupported(format!(
            "the yolo-cls kit reads no timm `config.json` (architecture `{}`): its rows state \
             their geometry",
            config.architecture
        )))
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
