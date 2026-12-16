//! # Mllama pretrained providers and factory
use alloc::sync::Arc;

use super::MllamaConstructConfig;
use crate::{
    data::builds::{
        BuildFactory,
        BuildProvider,
    },
    errors::BunsenResult,
    kits::support::pretrained::{
        default_lm_factory,
        default_lm_providers,
    },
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

/// Mllama's compiled-in providers: the catalog provider, over
/// the builds of the kit's contract in the process catalog
/// ([`default_lm_providers`] of [`MllamaConstructConfig`]).
pub fn default_mllama_providers() -> Vec<Arc<dyn BuildProvider>> {
    default_lm_providers::<MllamaConstructConfig>()
}

/// Mllama's factory over [`default_mllama_providers`], building through
/// [`MllamaConstructConfig`]: [`default_lm_factory`] of it.
///
/// # Errors
/// As [`BuildFactory::with_providers`], if two of the defaults share a
/// name, which the tests pin they do not.
pub fn default_mllama_factory() -> BunsenResult<BuildFactory<MllamaConstructConfig>> {
    default_lm_factory::<MllamaConstructConfig>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::{
            builds::{
                CONFIG,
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
        kits::{
            language::generation::mllama::pretrained::PREPROCESSOR_CONFIG,
            support::{
                construct::{
                    GENERATION_CONFIG,
                    TOKENIZER,
                    TOKENIZER_CONFIG,
                },
                pretrained::{
                    catalog_contracts::testing::assert_contract_slots,
                    testing::{
                        assert_committed_configs,
                        assert_lm_rows,
                    },
                },
            },
        },
        support::testing::testdata,
    };

    /// The kit's rows: the Llama 3.2 Vision builds of the built-in catalog's
    /// `llama.yml` (from
    /// `validation/catalog_builder/probe_contracts/llama.yml`).
    const NAMES: [&str; 2] = ["llama-3.2-11b-vision", "llama-3.2-11b-vision-instruct"];

    /// The factory lists every row, catalog first; every file of every row is
    /// pinned to one URL; the default is one of the rows.
    #[test]
    fn test_rows_are_pinned() {
        assert_lm_rows(
            &default_mllama_factory().unwrap(),
            "meta/llama",
            &NAMES,
            &[
                CONFIG,
                TOKENIZER,
                TOKENIZER_CONFIG,
                GENERATION_CONFIG,
                PREPROCESSOR_CONFIG,
            ],
            None,
        );
    }

    /// Each row's `config.json`, committed under `testdata/mllama/` at the
    /// row's digest, is the pinned one and reads as the kit's config.
    #[test]
    fn test_the_committed_configs_are_the_pinned_ones() {
        assert_committed_configs(
            &default_mllama_factory().unwrap(),
            &NAMES,
            &testdata!("mllama"),
        );
    }

    /// `contract.yml` loads as a base catalog's contracts, and its slots are
    /// the resource keys the loader reads, of the kinds it reads them as.
    #[test]
    fn test_the_contract_is_the_loaders() {
        assert_contract_slots(
            MLLAMA_CONTRACT,
            MLLAMA_CATALOG_CONTRACT,
            &[
                format!("{CHECKPOINT} [{SAFETENSORS}, {SAFETENSORS_INDEX}]"),
                format!("{CONFIG} [{JSON}]"),
                format!("{GENERATION_CONFIG} [{GENERATION_CONFIG_JSON}]"),
                format!("{PREPROCESSOR_CONFIG} [{JSON}]"),
                format!("{TOKENIZER} [{TOKENIZER_JSON}]"),
                format!("{TOKENIZER_CONFIG} [{TOKENIZER_CONFIG_JSON}]"),
            ],
        );
    }
}
