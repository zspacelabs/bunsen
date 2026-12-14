//! # Swin V2 pretrained providers

use alloc::sync::Arc;

use crate::{
    data::builds::{
        BuildFactory,
        BuildProvider,
    },
    errors::BunsenResult,
    kits::images::support::pretrained::timm_providers,
};

/// The Swin V2 kit's name: its rows' `kit` tag.
pub const SWIN_V2_KIT: &str = "swin_v2";

/// The key of the checkpoint in a Swin V2 resource set.
pub use crate::data::builds::CHECKPOINT;

/// What the swin v2 kit's loader implements, as a build catalog's contract:
/// `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const SWIN_V2_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's loader implements, by its name in the built-in
/// catalog's `$contracts`: the kit's `catalog:` rows are its builds.
pub const SWIN_V2_CATALOG_CONTRACT: &str = "swin-v2-classifier";

/// Swin V2's compiled-in providers: the catalog provider, over
/// the builds of the kit's contract in the process catalog.
pub fn default_swin_v2_providers() -> Vec<Arc<dyn BuildProvider>> {
    timm_providers(SWIN_V2_CATALOG_CONTRACT)
}

/// Swin V2's factory: [`default_swin_v2_providers`] behind
/// [`SwinV2ConstructConfig`](super::SwinV2ConstructConfig).
///
/// # Errors
/// As [`BuildFactory::register`](crate::data::builds::BuildFactory::register), if two of the defaults share a name,
/// which the tests pin they do not.
pub fn default_swin_v2_factory() -> BunsenResult<BuildFactory<super::SwinV2ConstructConfig>> {
    BuildFactory::new().with_providers(default_swin_v2_providers())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kits::images::{
        classification::swin::v2::SwinV2ContractConfig,
        support::{
            card::LABELS,
            pretrained::testing::assert_timm_defaults_register,
        },
    };

    /// Every row is a timm hub repo of an architecture the kit has a class of,
    /// pinned: its checkpoint and its `config.json`. Each binds `ImageNet`-1k's
    /// labels but the two `ms_in22k` pretrainings, whose 21841 classes no label
    /// set of the catalog's fits.
    #[test]
    fn test_every_row_is_a_pinned_timm_repo() {
        use crate::kits::images::support::pretrained::testing::{
            LabelRule,
            assert_timm_rows,
        };
        // The counts are the kit's builds in the built-in catalog,
        // `bunsen-catalog/catalog/swin-v2.yml`, its timm rows written by
        // `cargo catalog timm-rows --kit swin-v2`.
        let rows = assert_timm_rows::<SwinV2ContractConfig>(
            &super::super::default_swin_v2_factory().unwrap(),
            12,
            LabelRule::Any,
        );
        for (name, row) in rows {
            let labelled = row.resource_set().get(LABELS).is_some();
            assert_eq!(labelled, !name.ends_with(".ms_in22k"), "{name}");
        }
    }

    /// The default factory is the catalog provider, serving the kit.
    #[test]
    fn test_the_defaults_register() {
        assert_timm_defaults_register(&default_swin_v2_factory().unwrap());
    }
}
