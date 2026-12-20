//! # Constructing a pretrained Depth Anything model

use std::path::Path;

use burn::tensor::Device;

use crate::{
    blocks::images::models::dense_prediction::DensePredictionModel,
    data::{
        formats::LoadPolicy,
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::images::{
        depth::depth_anything::{
            DepthAnythingContractConfig,
            interop::{
                transformers::{
                    depth_anything_config_from_path,
                    load_depth_anything,
                },
                video_depth_anything::load_video_depth_anything,
            },
            pretrained::DEPTH_ANYTHING_KIT,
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

/// How a pretrained Depth Anything model is built: the config the model is
/// initialised from before the checkpoint is read into it.
///
/// The kit's [`ConstructInit`](crate::data::builds::ConstructInit) hook. It
/// builds a [`DensePredictionModel`] from the config, reads the checkpoint
/// into it with [`load_depth_anything`] (with
/// [`load_video_depth_anything`] for a temporal policy), and reads the
/// build's
/// [`ImageModelCard`]: its eval transform and its depth data (the depth set,
/// its kind and its resize). A depth map has no labels.
///
/// The config comes from [`with_config`](Self::with_config), which wins;
/// else from the build's `transformers` `config.json`
/// ([`depth_anything_config_from_path`]), unless the build states a
/// geometry, which wins over the file.
pub type DepthAnythingConstructConfig = ImageConstructConfig<DepthAnythingContractConfig>;

impl ImageKitContract for DepthAnythingContractConfig {
    type Model = DensePredictionModel;

    const CATALOG_CONTRACT: &'static str = super::DEPTH_ANYTHING_CATALOG_CONTRACT;
    const CONSTRUCT: &'static str = "DepthAnythingConstructConfig";
    const KIT: &'static str = DEPTH_ANYTHING_KIT;

    /// None: a depth map has no class head.
    fn num_classes(&self) -> Option<usize> {
        None
    }

    /// The stated geometry, when the build states one; else the
    /// `transformers` `config.json`'s
    /// ([`depth_anything_config_from_path`]).
    fn try_from_config_file(
        path: &Path,
        stated: Option<Self>,
    ) -> BunsenResult<Self> {
        match stated {
            Some(config) => Ok(config),
            None => depth_anything_config_from_path(path),
        }
    }

    /// A [temporal](DepthAnythingContractConfig::temporal) policy's
    /// checkpoint is upstream Video Depth Anything's
    /// ([`load_video_depth_anything`]); another's, `transformers`'
    /// ([`load_depth_anything`]).
    fn load(
        loaded: &LoadedResourceSet,
        config: &Self,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<DensePredictionModel> {
        match config.temporal {
            Some(_) => load_video_depth_anything(loaded, config, device, policy),
            None => load_depth_anything(loaded, config, device, policy),
        }
    }

    /// The depth data.
    fn finish_card(
        &self,
        card: ImageModelCard,
        _loaded: &LoadedResourceSet,
    ) -> BunsenResult<ImageModelCard> {
        Ok(card.with_task(self.depth_card()))
    }
}
