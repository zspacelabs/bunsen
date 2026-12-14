//! # `SKNet` pretrained providers

use alloc::sync::Arc;

use crate::{
    data::builds::{
        BuildFactory,
        BuildProvider,
    },
    errors::BunsenResult,
    kits::images::support::pretrained::timm_providers,
};

/// The `SKNet` kit's name: its rows' `kit` tag.
pub const SKNET_KIT: &str = "sknet";

/// The key of the checkpoint in a `SKNet` resource set.
pub use crate::data::builds::CHECKPOINT;

/// What the sknet kit's loader implements, as a build catalog's contract:
/// `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const SKNET_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's loader implements, by its name in the built-in
/// catalog's `$contracts`: the kit's `catalog:` rows are its builds.
pub const SKNET_CATALOG_CONTRACT: &str = "sknet-classifier";

/// `SKNet`'s compiled-in providers: the catalog provider, over
/// the builds of the kit's contract in the process catalog.
pub fn default_sknet_providers() -> Vec<Arc<dyn BuildProvider>> {
    timm_providers(SKNET_CATALOG_CONTRACT)
}

/// `SKNet`'s factory: [`default_sknet_providers`] behind
/// [`SKNetConstructConfig`](super::SKNetConstructConfig).
///
/// # Errors
/// As [`BuildFactory::register`](crate::data::builds::BuildFactory::register), if two of the defaults share a name,
/// which the tests pin they do not.
pub fn default_sknet_factory() -> BunsenResult<BuildFactory<super::SKNetConstructConfig>> {
    BuildFactory::new().with_providers(default_sknet_providers())
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::kits::images::{
        classification::sknet::SKNetContractConfig,
        support::pretrained::testing::assert_timm_defaults_register,
    };

    /// Every row is a timm hub repo of an architecture the kit has a class of,
    /// pinned: its checkpoint, its `config.json`, and `ImageNet`-1k's labels.
    #[test]
    fn test_every_row_is_a_pinned_timm_repo() {
        use crate::kits::images::support::pretrained::testing::{
            LabelRule,
            assert_timm_rows,
        };
        // The counts are the kit's builds in the built-in catalog,
        // `bunsen-catalog/catalog/sknet.yml`, its timm rows written by
        // `cargo catalog timm-rows --kit sknet`.
        assert_timm_rows::<SKNetContractConfig>(
            &super::super::default_sknet_factory().unwrap(),
            3,
            LabelRule::Counts(&[("imagenet/synsets-1k", 3)]),
        );
    }

    /// The default factory is the catalog provider, serving the kit.
    #[test]
    fn test_the_defaults_register() {
        assert_timm_defaults_register(&default_sknet_factory().unwrap());
    }
}
