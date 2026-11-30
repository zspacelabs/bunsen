//! # `CaiT` pretrained providers

use alloc::sync::Arc;

use crate::data::builds::BuildProvider;

/// The `CaiT` kit's name: its rows' `kit` tag.
pub const CAIT_KIT: &str = "cait";

/// The key of the checkpoint in a `CaiT` resource set.
pub use crate::data::builds::CHECKPOINT;

/// What the cait kit's loader implements, as a build catalog's contract:
/// `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const CAIT_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's loader implements, by its name in the built-in
/// catalog's `$contracts`: the kit's `catalog:` rows are its builds.
pub const CAIT_CATALOG_CONTRACT: &str = "cait-classifier";

/// `CaiT`'s compiled-in providers, in search order: the catalog provider,
/// then `hf:org/repo`, a timm hub repo of a `CaiT` the kit builds
/// (`hf:timm/cait_s24_224.fb_dist_in1k`): its
/// `model.safetensors` and its `config.json`, whose architecture names the
/// geometry.
pub fn default_cait_providers() -> Vec<Arc<dyn BuildProvider>> {
    crate::kits::images::support::pretrained::timm_providers(CAIT_CATALOG_CONTRACT)
}

/// `CaiT`'s factory: [`default_cait_providers`] behind [`CaitConstructConfig`](super::CaitConstructConfig).
///
/// # Errors
/// As [`BuildFactory::register`](crate::data::builds::BuildFactory::register), if two of the defaults share a name,
/// which the tests pin they do not.
pub fn default_cait_factory()
-> crate::errors::BunsenResult<crate::data::builds::BuildFactory<super::CaitConstructConfig>> {
    crate::data::builds::BuildFactory::new().with_providers(default_cait_providers())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The default factory is the catalog provider, then `hf:`, serving the
    /// kit.
    #[test]
    fn test_the_defaults_register() {
        crate::kits::images::support::pretrained::testing::assert_timm_defaults_register(
            &default_cait_factory().unwrap(),
        );
    }
}
