//! # `XCiT` pretrained providers

use alloc::sync::Arc;

use crate::{
    data::builds::{
        BuildFactory,
        BuildProvider,
    },
    errors::BunsenResult,
    kits::images::support::pretrained::timm_providers,
};

/// The `XCiT` kit's name: its rows' `kit` tag.
pub const XCIT_KIT: &str = "xcit";

/// The key of the checkpoint in an `XCiT` resource set.
pub use crate::data::builds::CHECKPOINT;

/// What the xcit kit's loader implements, as a build catalog's contract:
/// `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const XCIT_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's loader implements, by its name in the built-in
/// catalog's `$contracts`: the kit's `catalog:` rows are its builds.
pub const XCIT_CATALOG_CONTRACT: &str = "xcit-classifier";

/// `XCiT`'s compiled-in providers: the catalog provider, over
/// the builds of the kit's contract in the process catalog.
pub fn default_xcit_providers() -> Vec<Arc<dyn BuildProvider>> {
    timm_providers(XCIT_CATALOG_CONTRACT)
}

/// `XCiT`'s factory: [`default_xcit_providers`] behind [`XCiTConstructConfig`](super::XCiTConstructConfig).
///
/// # Errors
/// As [`BuildFactory::register`](crate::data::builds::BuildFactory::register), if two of the defaults share a name,
/// which the tests pin they do not.
pub fn default_xcit_factory() -> BunsenResult<BuildFactory<super::XCiTConstructConfig>> {
    BuildFactory::new().with_providers(default_xcit_providers())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kits::images::{
        classification::xcit::XCiTContractConfig,
        support::pretrained::testing::assert_timm_defaults_register,
    };

    /// Every row is a timm hub repo of an architecture the kit has a class of,
    /// pinned: its checkpoint and its `config.json`; every head is
    /// ImageNet-1k's and binds its labels.
    #[test]
    fn test_every_row_is_a_pinned_timm_repo() {
        use crate::kits::images::support::pretrained::testing::{
            LabelRule,
            assert_timm_rows,
        };
        // The counts are the kit's builds in the built-in catalog,
        // `bunsen-catalog/catalog/xcit.yml`, its timm rows written by
        // `cargo catalog timm-rows --kit xcit`.
        assert_timm_rows::<XCiTContractConfig>(
            &super::super::default_xcit_factory().unwrap(),
            42,
            LabelRule::Counts(&[("imagenet/synsets-1k", 42)]),
        );
    }

    /// The default factory is the catalog provider, serving the kit.
    #[test]
    fn test_the_defaults_register() {
        assert_timm_defaults_register(&default_xcit_factory().unwrap());
    }
}
