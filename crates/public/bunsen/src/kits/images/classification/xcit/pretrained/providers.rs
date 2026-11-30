//! # `XCiT` pretrained providers

use alloc::sync::Arc;

use crate::data::builds::BuildProvider;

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

/// `XCiT`'s compiled-in providers, in search order: the catalog provider,
/// then `hf:org/repo`, a timm hub repo of an `XCiT` the kit builds
/// (`hf:timm/xcit_small_12_p16_224.fb_in1k`): its
/// `model.safetensors` and its `config.json`, whose architecture names the
/// geometry.
pub fn default_xcit_providers() -> Vec<Arc<dyn BuildProvider>> {
    crate::kits::images::support::pretrained::timm_providers(XCIT_CATALOG_CONTRACT)
}

/// `XCiT`'s factory: [`default_xcit_providers`] behind [`XcitConstructConfig`](super::XcitConstructConfig).
///
/// # Errors
/// As [`BuildFactory::register`](crate::data::builds::BuildFactory::register), if two of the defaults share a name,
/// which the tests pin they do not.
pub fn default_xcit_factory()
-> crate::errors::BunsenResult<crate::data::builds::BuildFactory<super::XcitConstructConfig>> {
    crate::data::builds::BuildFactory::new().with_providers(default_xcit_providers())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The default factory is the catalog provider, then `hf:`, serving the
    /// kit.
    #[test]
    fn test_the_defaults_register() {
        crate::kits::images::support::pretrained::testing::assert_timm_defaults_register(
            &default_xcit_factory().unwrap(),
        );
    }
}
