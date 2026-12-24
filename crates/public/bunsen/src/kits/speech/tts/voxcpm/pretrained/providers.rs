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
    use crate::kits::speech::tts::voxcpm::pretrained::caramel_languages;

    /// The rows: Caramel-2 (the default) and its community fine-tunes, each
    /// by its qualified and short names, every file pinned to one URL on its
    /// own repo at its revision.
    #[test]
    fn test_the_rows_are_pinned_and_named() {
        let factory = default_caramel_factory();
        assert_eq!(factory.kit(), VOXCPM_KIT);
        assert_eq!(
            factory.ids(),
            [
                "catalog:cloudy/caramel/caramel-2",
                "catalog:pratos/caramel/caramel-2-hindi-marathi",
                "catalog:ekremcet/caramel/caramel-2-tr",
            ]
        );
        for (row, specs, repo) in [
            (
                DEFAULT_CARAMEL_MODEL,
                ["cloudy/caramel-2", "caramel-2"],
                "naklecha/caramel-2/resolve/c9d3330b16626cbbf49339387c67386326aed792/",
            ),
            (
                "pratos/caramel/caramel-2-hindi-marathi",
                ["pratos/caramel-2-hindi-marathi", "caramel-2-hindi-marathi"],
                "pratos/caramel-2-hindi-marathi/resolve/c56203963a856888d6dd9b62b09086bb52af3172/",
            ),
            (
                "ekremcet/caramel/caramel-2-tr",
                ["ekremcet/caramel-2-tr", "caramel-2-tr"],
                "ekremcet/caramel-2-tr/resolve/30fe07056aabfc4e2a23eba188b5e128fde1df52/",
            ),
        ] {
            for spec in [row].into_iter().chain(specs) {
                assert_eq!(factory.lookup(spec).unwrap().1.name, row, "{spec}");
            }
            let map = factory.lookup(row).unwrap().1.resource_set();
            map.validate();
            for key in [CHECKPOINT, CONFIG, TOKENIZER, VOCODER, VOICES] {
                let resource = map.get(key).unwrap_or_else(|| panic!("{row} {key}"));
                assert!(resource.is_pinned(), "{row} {key}");
                let urls = resource.urls();
                assert_eq!(urls.len(), 1, "{row} {key}");
                assert!(urls[0].contains(repo), "{}", urls[0]);
            }
        }
    }

    /// Each row's languages are its catalog row's `language` tag, the first
    /// its default; a given resource set's, Caramel-2's `en`.
    #[test]
    fn test_the_rows_languages() {
        use crate::data::builds::BuildRef;

        let factory = default_caramel_factory();
        for (row, languages) in [
            (DEFAULT_CARAMEL_MODEL, &["en"][..]),
            ("caramel-2-hindi-marathi", &["hi", "mr", "en"]),
            ("caramel-2-tr", &["tr"]),
        ] {
            let (provider, build) = factory.lookup(row).unwrap();
            let model = BuildRef::named(provider, build, Default::default());
            assert_eq!(caramel_languages(&model).unwrap(), languages, "{row}");
        }
        let given = BuildRef::Given(crate::data::resources::ResourceSet::new("given"));
        assert_eq!(caramel_languages(&given).unwrap(), ["en"]);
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
