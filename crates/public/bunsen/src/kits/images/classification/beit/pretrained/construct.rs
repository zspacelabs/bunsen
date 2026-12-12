//! # Constructing a `BEiT` pretrained

use burn::tensor::Device;

use crate::{
    blocks::transformers::models::vision_encoder::VisionEncoderModel,
    data::resources::LoadedResourceSet,
    errors::BunsenResult,
    kits::images::{
        classification::beit::{
            BeitContractConfig,
            interop::timm::{
                beit_contract_config,
                load_beit,
            },
            pretrained::BEIT_KIT,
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

/// How a `BEiT` pretrained is built: the config the model is initialised from
/// before the checkpoint is read into it.
///
/// `BEiT`'s [`ConstructInit`](crate::data::builds::ConstructInit) hook, behind
/// [`default_beit_factory`](super::default_beit_factory). It builds a
/// [`VisionEncoderModel`] from the config, reads the checkpoint into it with
/// [`load_beit`], and reads the build's [`ImageModelCard`](crate::kits::images::support::card::ImageModelCard): its eval transform
/// and labels.
///
/// The config comes from [`with_config`](Self::with_config), which wins and
/// is what a given path needs; else from the geometry the build states;
/// else, for a timm hub repo, from its `config.json`
/// ([`beit_contract_config`]): its architecture, classes, pool and size.
pub type BeitConstructConfig = ImageConstructConfig<BeitContractConfig>;

impl ImageKitContract for BeitContractConfig {
    type Model = VisionEncoderModel;

    const CATALOG_CONTRACT: &'static str = super::BEIT_CATALOG_CONTRACT;
    const CONSTRUCT: &'static str = "BeitConstructConfig";
    const KIT: &'static str = BEIT_KIT;

    fn num_classes(&self) -> Option<usize> {
        Some(self.vit.num_classes)
    }

    fn from_timm_config(config: &TimmModelConfigMirror) -> BunsenResult<Self> {
        beit_contract_config(config)
    }

    fn with_timm_config(
        self,
        config: &TimmModelConfigMirror,
    ) -> BunsenResult<Self> {
        crate::kits::images::classification::beit::interop::timm::with_beit_timm_config(
            self, config,
        )
    }

    fn load(
        loaded: &LoadedResourceSet,
        config: &Self,
        device: &Device,
        policy: crate::data::formats::LoadPolicy,
    ) -> BunsenResult<VisionEncoderModel> {
        load_beit(loaded, config, device, policy)
    }
}
