//! # `VoxCPM` pretrained providers

use alloc::{
    sync::Arc,
    vec,
    vec::Vec,
};

use super::CaramelConstructConfig;
use crate::{
    data::builds::{
        BuildFactory,
        BuildProvider,
    },
    errors::WithOkOrPanic,
};

/// The `VoxCPM` kit's name: its rows' `kit` tag.
pub const VOXCPM_KIT: &str = "voxcpm";

/// The key of the acoustic model's checkpoint in a `VoxCPM` resource set.
pub use crate::data::builds::CHECKPOINT;

/// The key of `config.json`.
pub const CONFIG: &str = "config";

/// The key of the tokenizer.
pub const TOKENIZER: &str = "tokenizer";

/// The key of the vocoder's checkpoint.
pub const VOCODER: &str = "vocoder";

/// The key of the stock voices.
pub const VOICES: &str = "voices";

/// The format of a safetensors file.
pub use crate::data::resources::SAFETENSORS;

/// What the voxcpm kit's loaders implement, as a build catalog's contracts,
/// one per upstream layout: `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const VOXCPM_CONTRACT: &str = include_str!("contract.yml");

/// The contract the `caramel` loader implements, by its name in the built-in
/// catalog's `$contracts`: Caramel-2's release layout.
pub const CARAMEL_CATALOG_CONTRACT: &str = "caramel-tts";

/// The name [`default_caramel_factory`] loads when a caller names none.
pub const DEFAULT_CARAMEL_MODEL: &str = "cloudy/caramel/caramel-2";

/// The `caramel` loader's compiled-in providers: the catalog provider of
/// [`CARAMEL_CATALOG_CONTRACT`].
pub fn default_caramel_providers() -> Vec<Arc<dyn BuildProvider>> {
    vec![Arc::new(
        crate::data::catalog::ProcessCatalog::expect_provider(CARAMEL_CATALOG_CONTRACT),
    )]
}

/// The `caramel` loader's factory: [`default_caramel_providers`] behind
/// [`CaramelConstructConfig`].
///
/// # Panics
/// When two of the defaults share a name: a bunsen bug, which the kit's tests
/// rule out.
pub fn default_caramel_factory() -> BuildFactory<CaramelConstructConfig> {
    BuildFactory::new()
        .try_with_providers(default_caramel_providers())
        .ok_or_panic()
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    /// The one row, by its qualified and short names, every file pinned to
    /// one URL on Cloudy's repo at its revision.
    #[test]
    fn test_the_row_is_pinned_and_named() {
        let factory = default_caramel_factory();
        assert_eq!(factory.kit(), VOXCPM_KIT);
        assert_eq!(factory.ids(), ["catalog:cloudy/caramel/caramel-2"]);
        for spec in ["cloudy/caramel/caramel-2", "cloudy/caramel-2", "caramel-2"] {
            assert_eq!(
                factory.lookup(spec).unwrap().1.name,
                DEFAULT_CARAMEL_MODEL,
                "{spec}"
            );
        }
        let map = factory
            .lookup(DEFAULT_CARAMEL_MODEL)
            .unwrap()
            .1
            .resource_set();
        map.validate();
        for key in [CHECKPOINT, CONFIG, TOKENIZER, VOCODER, VOICES] {
            let resource = map.get(key).unwrap_or_else(|| panic!("{key}"));
            assert!(resource.is_pinned(), "{key}");
            let urls = resource.urls();
            assert_eq!(urls.len(), 1, "{key}");
            assert!(
                urls[0].contains(
                    "naklecha/caramel-2/resolve/c9d3330b16626cbbf49339387c67386326aed792/"
                ),
                "{}",
                urls[0]
            );
        }
    }

    /// `contract.yml` loads as a base catalog's contracts, and its slots are
    /// the resource keys the loader reads, of the kinds it reads them as.
    #[test]
    fn test_the_contract_is_the_loaders() {
        use crate::kits::support::pretrained::catalog_contracts::testing::contract_lines;
        assert_eq!(
            contract_lines(VOXCPM_CONTRACT),
            [
                format!("caramel-tts: {CHECKPOINT} [{SAFETENSORS}]"),
                format!("caramel-tts: {CONFIG} [json]"),
                format!("caramel-tts: {TOKENIZER} [tokenizer.json]"),
                format!("caramel-tts: {VOCODER} [{SAFETENSORS}]"),
                format!("caramel-tts: {VOICES} [{SAFETENSORS}]"),
            ]
        );
    }
}
