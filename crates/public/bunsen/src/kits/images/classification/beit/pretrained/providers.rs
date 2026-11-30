//! # `BEiT` pretrained providers

use alloc::sync::Arc;

use crate::data::builds::BuildProvider;

/// The `BEiT` kit's name: its rows' `kit` tag.
pub const BEIT_KIT: &str = "beit";

/// The key of the checkpoint in a `BEiT` resource set.
pub use crate::data::builds::CHECKPOINT;

/// What the beit kit's loader implements, as a build catalog's contract:
/// `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const BEIT_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's loader implements, by its name in the built-in
/// catalog's `$contracts`: the kit's `catalog:` rows are its builds.
pub const BEIT_CATALOG_CONTRACT: &str = "beit-classifier";

/// `BEiT`'s compiled-in providers, in search order: the catalog provider,
/// then `hf:org/repo`, a timm hub repo of a `BEiT` the kit builds
/// (`hf:timm/beit_base_patch16_224.in22k_ft_in22k_in1k`): its
/// `model.safetensors` and its `config.json`, whose architecture names the
/// geometry.
pub fn default_beit_providers() -> Vec<Arc<dyn BuildProvider>> {
    crate::kits::images::support::pretrained::timm_providers(BEIT_CATALOG_CONTRACT)
}

/// `BEiT`'s factory: [`default_beit_providers`] behind [`BeitConstructConfig`](super::BeitConstructConfig).
///
/// # Errors
/// As [`BuildFactory::register`](crate::data::builds::BuildFactory::register), if two of the defaults share a name,
/// which the tests pin they do not.
pub fn default_beit_factory()
-> crate::errors::BunsenResult<crate::data::builds::BuildFactory<super::BeitConstructConfig>> {
    crate::data::builds::BuildFactory::new().with_providers(default_beit_providers())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The default factory is the catalog provider, then `hf:`, serving the
    /// kit.
    #[test]
    fn test_the_defaults_register() {
        crate::kits::images::support::pretrained::testing::assert_timm_defaults_register(
            &default_beit_factory().unwrap(),
        );
    }
}
