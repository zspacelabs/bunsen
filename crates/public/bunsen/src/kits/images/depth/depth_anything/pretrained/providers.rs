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
    use alloc::format;

    use super::*;
    use crate::kits::{
        images::support::card::EVAL_TRANSFORM,
        support::pretrained::catalog_contracts::testing::assert_contract_slots,
    };

    /// `depth-anything` holds the checkpoint, its `config.json` and the eval
    /// transform, by the names the loader reads.
    #[test]
    fn test_the_contract() {
        assert_contract_slots(
            DEPTH_ANYTHING_CONTRACT,
            DEPTH_ANYTHING_CATALOG_CONTRACT,
            &[
                format!("{CHECKPOINT} [safetensors]"),
                format!("{CONFIG} [json]"),
                format!("{EVAL_TRANSFORM}: \"$object\""),
            ],
        );
    }

    /// The factory serves the kit's contract.
    #[test]
    fn test_the_factory_serves_the_kit() {
        let factory = default_depth_anything_factory();
        assert_eq!(factory.kit(), DEPTH_ANYTHING_KIT);
    }
}
