//! # Constructing a Swin V2 pretrained

use burn::tensor::Device;

use crate::{
    blocks::transformers::models::staged_vision_encoder::StagedVisionEncoderModel,
    data::{
        formats::LoadPolicy,
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::images::{
        classification::swin::{
            interop::timm::load_swin,
            v2::{
                SwinV2ContractConfig,
                interop::timm::{
                    swin_v2_contract_config,
                    try_with_swin_v2_timm_config,
                },
                pretrained::{
                    CHECKPOINT,
                    SWIN_V2_KIT,
                },
            },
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

/// How a Swin V2 pretrained is built: the config the model is initialised from
/// before the checkpoint is read into it.
///
/// Swin V2's [`ConstructInit`](crate::data::builds::ConstructInit) hook, behind
/// [`default_swin_v2_factory`](super::default_swin_v2_factory). It builds a
/// [`StagedVisionEncoderModel`] from the config, reads the checkpoint into it
/// with [`load_swin`], and reads the build's [`ImageModelCard`](crate::kits::images::support::card::ImageModelCard): its eval
/// transform and labels.
///
/// The config comes from [`with_config`](Self::with_config), which wins and
/// is what a given path needs; else from the geometry the build states;
/// else, for a timm hub repo, from its `config.json`
/// ([`swin_v2_contract_config`]): its architecture, classes, pool and size.
pub type SwinV2ConstructConfig = ImageConstructConfig<SwinV2ContractConfig>;

impl ImageKitContract for SwinV2ContractConfig {
    type Model = StagedVisionEncoderModel;

    const CATALOG_CONTRACT: &'static str = super::SWIN_V2_CATALOG_CONTRACT;
    const CONSTRUCT: &'static str = "SwinV2ConstructConfig";
    const KIT: &'static str = SWIN_V2_KIT;

    fn num_classes(&self) -> Option<usize> {
        Some(self.num_classes)
    }

    fn from_timm_config(config: &TimmModelConfigMirror) -> BunsenResult<Self> {
        swin_v2_contract_config(config)
    }

    fn try_with_timm_config(
        self,
        config: &TimmModelConfigMirror,
    ) -> BunsenResult<Self> {
        try_with_swin_v2_timm_config(self, config)
    }

    fn load(
        loaded: &LoadedResourceSet,
        config: &Self,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<StagedVisionEncoderModel> {
        load_swin(loaded, CHECKPOINT, config, device, policy)
    }
}
