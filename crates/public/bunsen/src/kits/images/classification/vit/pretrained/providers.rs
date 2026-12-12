//! # `ViT` pretrained providers

use alloc::sync::Arc;

use crate::data::builds::BuildProvider;

/// The `ViT` kit's name: its rows' `kit` tag.
pub const VIT_KIT: &str = "vit";

/// The key of the checkpoint in a `ViT` resource set.
pub use crate::data::builds::CHECKPOINT;

/// What the vit kit's loader implements, as a build catalog's contract:
/// `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const VIT_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's loader implements, by its name in the built-in
/// catalog's `$contracts`: the kit's `catalog:` rows are its builds.
pub const VIT_CATALOG_CONTRACT: &str = "vit-classifier";

/// `ViT`'s compiled-in providers, in search order: the catalog provider, then
/// `hf:org/repo`, a timm hub repo of a `ViT` the kit builds
/// (`hf:timm/vit_base_patch16_224.augreg2_in21k_ft_in1k`): its
/// `model.safetensors` and its `config.json`, whose architecture names the
/// geometry.
pub fn default_vit_providers() -> Vec<Arc<dyn BuildProvider>> {
    crate::kits::images::support::pretrained::timm_providers(VIT_CATALOG_CONTRACT)
}

/// `ViT`'s factory: [`default_vit_providers`] behind [`ViTConstructConfig`](super::ViTConstructConfig).
///
/// # Errors
/// As [`BuildFactory::register`](crate::data::builds::BuildFactory::register), if two of the defaults share a name,
/// which the tests pin they do not.
pub fn default_vit_factory()
-> crate::errors::BunsenResult<crate::data::builds::BuildFactory<super::ViTConstructConfig>> {
    crate::data::builds::BuildFactory::new().with_providers(default_vit_providers())
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::kits::images::classification::vit::ViTContractConfig;

    /// Every row is a timm hub repo of an architecture the kit has a class of,
    /// pinned: its checkpoint and its `config.json`. A row with labels names
    /// them too; the headless towers (`DINOv2`'s, `SigLIP`'s, C-RADIO's), the
    /// CLIP projections and the iNaturalist heads have none.
    #[test]
    fn test_every_row_is_a_pinned_timm_repo() {
        use crate::kits::images::support::pretrained::testing::{
            LabelRule,
            assert_timm_rows,
        };
        // The counts are the kit's builds in the built-in catalog,
        // `bunsen-catalog/catalog/vit.yml`, its timm rows written by
        // `cargo catalog timm-rows --kit vit`.
        assert_timm_rows::<ViTContractConfig>(
            &super::super::default_vit_factory().unwrap(),
            305,
            LabelRule::Counts(&[
                ("", 177),
                ("imagenet/synsets-12k", 14),
                ("imagenet/synsets-1k", 99),
                ("imagenet/synsets-21k-goog", 14),
                ("imagenet/synsets-21k-miil", 1),
            ]),
        );
    }

    /// The default factory is the catalog provider, then `hf:`, serving the
    /// kit.
    #[test]
    fn test_the_defaults_register() {
        crate::kits::images::support::pretrained::testing::assert_timm_defaults_register(
            &default_vit_factory().unwrap(),
        );
    }
}
