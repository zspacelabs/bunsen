//! # Constructing a `ViT` pretrained

use burn::tensor::Device;

use crate::{
    blocks::transformers::models::vision_encoder::VisionEncoderModel,
    data::{
        formats::LoadPolicy,
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::images::{
        classification::vit::{
            ViTContractConfig,
            interop::timm::{
                load_vit,
                try_with_timm_config,
                vit_contract_config,
            },
            pretrained::VIT_KIT,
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

/// How a `ViT` pretrained is built: the config the model is initialised from
/// before the checkpoint is read into it.
///
/// `ViT`'s [`ConstructInit`](crate::data::builds::ConstructInit) hook, behind
/// [`default_vit_factory`](super::default_vit_factory). It builds a
/// [`VisionEncoderModel`] from the config, reads the checkpoint into it with
/// [`load_vit`], and reads the build's [`ImageModelCard`](crate::kits::images::support::card::ImageModelCard): its eval transform
/// and labels.
///
/// The config comes from [`with_config`](Self::with_config), which wins and
/// is what a given path needs; else from the geometry the build states;
/// else, for a timm hub repo, from its `config.json`
/// ([`vit_contract_config`]): its architecture, classes, pool and size.
pub type ViTConstructConfig = ImageConstructConfig<ViTContractConfig>;

impl ImageKitContract for ViTContractConfig {
    type Model = VisionEncoderModel;

    const CATALOG_CONTRACT: &'static str = super::VIT_CATALOG_CONTRACT;
    const CONSTRUCT: &'static str = "ViTConstructConfig";
    const KIT: &'static str = VIT_KIT;

    fn num_classes(&self) -> Option<usize> {
        Some(self.num_classes)
    }

    fn from_timm_config(config: &TimmModelConfigMirror) -> BunsenResult<Self> {
        vit_contract_config(config)
    }

    fn try_with_timm_config(
        self,
        config: &TimmModelConfigMirror,
    ) -> BunsenResult<Self> {
        try_with_timm_config(self, config)
    }

    fn load(
        loaded: &LoadedResourceSet,
        config: &Self,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<VisionEncoderModel> {
        load_vit(loaded, config, device, policy)
    }
}
