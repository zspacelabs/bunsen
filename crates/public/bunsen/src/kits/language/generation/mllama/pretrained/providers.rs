//! # Mllama pretrained providers and factory
use alloc::sync::Arc;

use super::MllamaConstructConfig;
use crate::{
    data::builds::{
        BuildFactory,
        BuildProvider,
    },
    errors::BunsenResult,
};

/// The Mllama kit's name: its rows' `kit` tag.
pub const MLLAMA_KIT: &str = "mllama";

/// The key of the checkpoint in an Mllama resource set: one
/// `model.safetensors`, or `checkpoint.index` and its shards
/// `checkpoint.<n>`.
pub use crate::data::builds::CHECKPOINT;

/// What the mllama kit's loader implements, as a build catalog's contract:
/// `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const MLLAMA_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's loader implements, by its name in the built-in
/// catalog's `$contracts`: the kit's `catalog:` rows are its builds.
pub const MLLAMA_CATALOG_CONTRACT: &str = "mllama-lm";

/// The name [`default_mllama_factory`] loads when a caller names none.
pub const DEFAULT_MLLAMA_MODEL: &str = "meta/llama/llama-3.2-11b-vision-instruct";

/// Mllama's compiled-in providers, in search order: the catalog provider,
/// then `hf:org/repo`, a Hugging Face repo in `transformers`'
/// `MllamaForConditionalGeneration` layout (its safetensors checkpoint and
/// its `config.json`), with its tokenizer, generation and preprocessor
/// files when it has them.
pub fn default_mllama_providers() -> Vec<Arc<dyn BuildProvider>> {
    vec![
        Arc::new(crate::data::catalog::ProcessCatalog::expect_provider(
            MLLAMA_CATALOG_CONTRACT,
        )),
        Arc::new(
            crate::kits::support::pretrained::transformers_lm_hf_provider(
                false,
                "transformers' `MllamaForConditionalGeneration` layout",
            ),
        ),
    ]
}

/// Mllama's factory over [`default_mllama_providers`], building through
/// [`MllamaConstructConfig`].
///
/// # Errors
/// As [`BuildFactory::with_providers`], if two of the defaults share a
/// name, which the tests pin they do not.
pub fn default_mllama_factory() -> BunsenResult<BuildFactory<MllamaConstructConfig>> {
    BuildFactory::new().with_providers(default_mllama_providers())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::{
        data::{
            builds::CONFIG,
            pretrained::Prefabs,
        },
        kits::{
            language::generation::mllama::{
                blocks::MllamaConfig,
                interop::transformers::mllama_config_from_str,
                pretrained::PREPROCESSOR_CONFIG,
            },
            support::construct::{
                GENERATION_CONFIG,
                TOKENIZER,
                TOKENIZER_CONFIG,
            },
        },
        support::testing::{
            config_eq,
            testdata,
        },
    };

    /// The kit's rows: the Llama 3.2 Vision builds of the built-in catalog's
    /// `llama.yml` (from
    /// `validation/catalog_builder/probe_contracts/llama.yml`).
    const NAMES: [&str; 2] = ["llama-3.2-11b-vision", "llama-3.2-11b-vision-instruct"];

    /// The factory lists every row, catalog first; every file of every row is
    /// pinned to one URL; the default is the Instruct row.
    #[test]
    fn test_rows_are_pinned() {
        let factory = default_mllama_factory().unwrap();
        crate::kits::support::pretrained::testing::assert_catalog_then_hf(&factory);
        assert_eq!(
            factory.ids(),
            NAMES
                .iter()
                .map(|n| format!("catalog:meta/llama/{n}"))
                .collect::<Vec<_>>()
        );
        crate::kits::support::pretrained::testing::assert_rows_pinned(
            &factory,
            &[
                CONFIG,
                TOKENIZER,
                TOKENIZER_CONFIG,
                GENERATION_CONFIG,
                PREPROCESSOR_CONFIG,
            ],
            None,
        );
        assert_eq!(
            factory.lookup(DEFAULT_MLLAMA_MODEL).unwrap().1.name,
            "meta/llama/llama-3.2-11b-vision-instruct"
        );
    }

    /// Each row's `config.json`, committed under `testdata/mllama/` at the
    /// row's digest, is its prefab's geometry.
    #[test]
    fn test_rows_match_their_prefabs() {
        let factory = default_mllama_factory().unwrap();
        for name in NAMES {
            let (_, row) = factory.lookup(name).unwrap();
            let map = &row.resource_set();
            let path = testdata!(format!("mllama/{name}.config.json"));
            assert_eq!(
                Some(crate::data::cache::sha256_of(std::path::Path::new(&path)).unwrap()),
                map.get(CONFIG).unwrap().sha256,
                "{name}: the committed config.json is the pinned one"
            );
            let config = mllama_config_from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            assert!(
                config_eq(&MllamaConfig::expect_prefab(name), &config),
                "{name}: its config.json is not its prefab's geometry"
            );
        }
    }

    /// `contract.yml` loads as a base catalog's contracts, and its slots are
    /// the resource keys the loader reads, of the kinds it reads them as.
    #[test]
    fn test_the_contract_is_the_loaders() {
        use crate::{
            data::{
                builds::{
                    GENERATION_CONFIG_JSON,
                    TOKENIZER_CONFIG_JSON,
                    TOKENIZER_JSON,
                },
                resources::{
                    JSON,
                    SAFETENSORS,
                    SAFETENSORS_INDEX,
                },
            },
            kits::support::pretrained::catalog_contracts::testing::contract_lines,
        };
        assert_eq!(
            contract_lines(MLLAMA_CONTRACT),
            [
                format!("mllama-lm: {CHECKPOINT} [{SAFETENSORS}, {SAFETENSORS_INDEX}]"),
                format!("mllama-lm: {CONFIG} [{JSON}]"),
                format!("mllama-lm: {GENERATION_CONFIG} [{GENERATION_CONFIG_JSON}]"),
                format!("mllama-lm: {PREPROCESSOR_CONFIG} [{JSON}]"),
                format!("mllama-lm: {TOKENIZER} [{TOKENIZER_JSON}]"),
                format!("mllama-lm: {TOKENIZER_CONFIG} [{TOKENIZER_CONFIG_JSON}]"),
            ]
        );
    }
}
