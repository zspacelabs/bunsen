//! # Constructing a `CaiT` pretrained

use burn::tensor::Device;

use crate::{
    blocks::transformers::models::vision_encoder::VisionEncoderModel,
    data::resources::LoadedResourceSet,
    errors::BunsenResult,
    kits::images::{
        classification::cait::{
            CaitContractConfig,
            interop::timm::{
                cait_contract_config,
                load_cait,
            },
            pretrained::CAIT_KIT,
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

/// How a `CaiT` pretrained is built: the config the model is initialised from
/// before the checkpoint is read into it.
///
/// `CaiT`'s [`ConstructInit`](crate::data::builds::ConstructInit) hook, behind
/// [`default_cait_factory`](super::default_cait_factory). It builds a
/// [`VisionEncoderModel`] from the config, reads the checkpoint into it with
/// [`load_cait`], and reads the build's [`ImageModelCard`](crate::kits::images::support::card::ImageModelCard): its eval transform
/// and labels.
///
/// The config comes from [`with_config`](Self::with_config), which wins and
/// is what a given path needs; else from the geometry the build states;
/// else, for a timm hub repo, from its `config.json`
/// ([`cait_contract_config`]): its architecture, classes, pool and size.
pub type CaitConstructConfig = ImageConstructConfig<CaitContractConfig>;

impl ImageKitContract for CaitContractConfig {
    type Model = VisionEncoderModel;

    const CATALOG_CONTRACT: &'static str = super::CAIT_CATALOG_CONTRACT;
    const CONSTRUCT: &'static str = "CaitConstructConfig";
    const KIT: &'static str = CAIT_KIT;

    fn num_classes(&self) -> Option<usize> {
        Some(self.vit.num_classes)
    }

    fn from_timm_config(config: &TimmModelConfigMirror) -> BunsenResult<Self> {
        cait_contract_config(config)
    }

    fn with_timm_config(
        self,
        config: &TimmModelConfigMirror,
    ) -> BunsenResult<Self> {
        crate::kits::images::classification::cait::interop::timm::with_cait_timm_config(
            self, config,
        )
    }

    fn load(
        loaded: &LoadedResourceSet,
        config: &Self,
        device: &Device,
        policy: crate::data::formats::LoadPolicy,
    ) -> BunsenResult<VisionEncoderModel> {
        load_cait(loaded, config, device, policy)
    }
}
