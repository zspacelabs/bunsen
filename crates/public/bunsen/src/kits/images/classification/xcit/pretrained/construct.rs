//! # Constructing an `XCiT` pretrained

use burn::tensor::Device;

use crate::{
    blocks::transformers::models::vision_encoder::VisionEncoderModel,
    data::resources::LoadedResourceSet,
    errors::BunsenResult,
    kits::images::{
        classification::xcit::{
            XcitContractConfig,
            interop::timm::{
                load_xcit,
                xcit_contract_config,
            },
            pretrained::XCIT_KIT,
        },
        support::{
            pretrained::{
                ImageConstructConfig,
                ImageKitContract,
            },
            timm::interop::TimmModelConfigMirror,
        },
    },
};

/// How an `XCiT` pretrained is built: the config the model is initialised from
/// before the checkpoint is read into it.
///
/// `XCiT`'s [`ConstructInit`](crate::data::builds::ConstructInit) hook, behind
/// [`default_xcit_factory`](super::default_xcit_factory). It builds a
/// [`VisionEncoderModel`] from the config, reads the checkpoint into it with
/// [`load_xcit`], and reads the build's [`ImageModelCard`](crate::kits::images::support::card::ImageModelCard): its eval transform
/// and labels.
///
/// The config comes from [`with_config`](Self::with_config), which wins and
/// is what a given path needs; else from the geometry the build states;
/// else, for a timm hub repo, from its `config.json`
/// ([`xcit_contract_config`]): its architecture, classes, pool and size.
pub type XcitConstructConfig = ImageConstructConfig<XcitContractConfig>;

impl ImageKitContract for XcitContractConfig {
    type Model = VisionEncoderModel;

    const CATALOG_CONTRACT: &'static str = super::XCIT_CATALOG_CONTRACT;
    const CONSTRUCT: &'static str = "XcitConstructConfig";
    const KIT: &'static str = XCIT_KIT;

    fn num_classes(&self) -> Option<usize> {
        Some(self.num_classes)
    }

    fn from_timm_config(config: &TimmModelConfigMirror) -> BunsenResult<Self> {
        xcit_contract_config(config)
    }

    fn with_timm_config(
        self,
        config: &TimmModelConfigMirror,
    ) -> BunsenResult<Self> {
        crate::kits::images::classification::xcit::interop::timm::with_xcit_timm_config(
            self, config,
        )
    }

    fn load(
        loaded: &LoadedResourceSet,
        config: &Self,
        device: &Device,
        policy: crate::data::formats::LoadPolicy,
    ) -> BunsenResult<VisionEncoderModel> {
        load_xcit(loaded, config, device, policy)
    }
}
