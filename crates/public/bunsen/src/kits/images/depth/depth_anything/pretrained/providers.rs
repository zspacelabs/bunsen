//! # Depth Anything pretrained providers

use alloc::{
    sync::Arc,
    vec,
    vec::Vec,
};

use crate::{
    data::{
        builds::{
            BuildFactory,
            BuildProvider,
        },
        catalog::ProcessCatalog,
    },
    errors::WithOkOrPanic,
};

/// The Depth Anything kit's name: its rows' `kit` tag.
pub const DEPTH_ANYTHING_KIT: &str = "depth_anything";

/// The keys of the checkpoint and of its `config.json` in a Depth Anything
/// resource set.
pub use crate::data::builds::{
    CHECKPOINT,
    CONFIG,
};

/// What the `depth_anything` kit's loader implements, as a build catalog's
/// contract: `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const DEPTH_ANYTHING_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's loader implements, by its name in the built-in
/// catalog's `$contracts`: the kit's `catalog:` rows are its builds.
pub const DEPTH_ANYTHING_CATALOG_CONTRACT: &str = "depth-anything";

/// The video depth estimator a caller loads when it names none: Video Depth
/// Anything Small, relative depth over clips of 32 frames.
pub const DEFAULT_VIDEO_DEPTH_ANYTHING_MODEL: &str =
    "depth-anything/video-depth-anything/video-depth-anything-small";

/// The kit's compiled-in providers: the built-in catalog's provider of
/// [`DEPTH_ANYTHING_CATALOG_CONTRACT`].
pub fn default_depth_anything_providers() -> Vec<Arc<dyn BuildProvider>> {
    vec![Arc::new(ProcessCatalog::expect_provider(
        DEPTH_ANYTHING_CATALOG_CONTRACT,
    ))]
}

/// The kit's factory: [`default_depth_anything_providers`] behind
/// [`DepthAnythingConstructConfig`](super::DepthAnythingConstructConfig).
///
/// # Panics
/// When two of the defaults share a name: a bunsen bug, which the kit's tests
/// rule out.
pub fn default_depth_anything_factory() -> BuildFactory<super::DepthAnythingConstructConfig> {
    BuildFactory::new()
        .try_with_providers(default_depth_anything_providers())
        .ok_or_panic()
}

#[cfg(test)]
mod tests {
    use alloc::{
        format,
        string::ToString,
    };

    use super::*;
    use crate::{
        blocks::images::models::dense_prediction::DensePredictionMeta,
        burner::module::ToStructureConfig,
        data::builds::GEOMETRY,
        kits::{
            images::{
                depth::depth_anything::{
                    DepthAnythingContractConfig,
                    DepthAnythingOutput,
                },
                support::card::EVAL_TRANSFORM,
            },
            support::pretrained::catalog_contracts::testing::assert_contract_slots,
        },
    };

    /// `depth-anything` holds the checkpoint (`transformers`' safetensors, or
    /// upstream Video Depth Anything's `.pth`), its `config.json` or a stated
    /// geometry, and the eval transform, by the names the loader reads.
    #[test]
    fn test_the_contract() {
        assert_contract_slots(
            DEPTH_ANYTHING_CONTRACT,
            DEPTH_ANYTHING_CATALOG_CONTRACT,
            &[
                format!("{CHECKPOINT} [safetensors, pytorch]"),
                format!("{CONFIG}? [json]"),
                format!("{EVAL_TRANSFORM}: \"$object\""),
                format!("{GEOMETRY}?: \"geometry\""),
            ],
        );
    }

    /// The kit's 15 rows: Depth Anything V2's nine, each a `-hf` repo's
    /// safetensors and `config.json`; Video Depth Anything's six, each an
    /// upstream `.pth` in a stated temporal geometry that lowers, upstream's
    /// window of 32 frames, its head a `ReLU` one in metres for a metric
    /// repo's, else relative.
    #[test]
    fn test_the_rows() {
        let rows = default_depth_anything_factory().list();
        assert_eq!(rows.len(), 15);
        let mut video = 0;
        for (_, row) in &rows {
            let name = row.name.to_string();
            let map = row.resource_set();
            let checkpoint = map.get(CHECKPOINT).unwrap();
            let Some(geometry) = row.args.get(GEOMETRY) else {
                assert_eq!(checkpoint.format.as_deref(), Some("safetensors"), "{name}");
                assert_eq!(map.get(CONFIG).unwrap().file, "config.json", "{name}");
                continue;
            };
            video += 1;
            assert_eq!(checkpoint.format.as_deref(), Some("pytorch"), "{name}");
            assert!(checkpoint.file.ends_with(".pth"), "{name}");
            assert!(map.get(CONFIG).is_none(), "{name}");
            let config: DepthAnythingContractConfig =
                serde_json::from_value(geometry.value.clone()).unwrap();
            let structure = config.try_to_structure().unwrap();
            assert_eq!(structure.try_frames().unwrap(), Some(32), "{name}");
            let output = if name.contains("/metric-video-depth-anything-") {
                DepthAnythingOutput::MetricRelu
            } else {
                DepthAnythingOutput::Relative
            };
            assert_eq!(config.output, output, "{name}");
        }
        assert_eq!(video, 6);
    }

    /// The video default is one of the kit's rows, a model of clips of
    /// frames.
    #[test]
    fn test_the_video_default_is_listed() {
        let rows = default_depth_anything_factory().list();
        let (_, row) = rows
            .iter()
            .find(|(_, row)| row.name.to_string() == DEFAULT_VIDEO_DEPTH_ANYTHING_MODEL)
            .expect("the default is a row");
        let config: DepthAnythingContractConfig =
            serde_json::from_value(row.args.get(GEOMETRY).unwrap().value.clone()).unwrap();
        assert_eq!(
            config.try_to_structure().unwrap().try_frames().unwrap(),
            Some(32)
        );
    }

    /// The factory serves the kit's contract.
    #[test]
    fn test_the_factory_serves_the_kit() {
        let factory = default_depth_anything_factory();
        assert_eq!(factory.kit(), DEPTH_ANYTHING_KIT);
    }
}
