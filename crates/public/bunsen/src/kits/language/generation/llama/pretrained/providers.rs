//! # Llama pretrained providers and factory
use alloc::sync::Arc;

use super::LlamaConstructConfig;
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

/// The Llama kit's name: its rows' `kit` tag.
pub const LLAMA_KIT: &str = "llama";

/// The key of the checkpoint in a Llama resource set: one
/// `model.safetensors`, or `checkpoint.index` and its shards
/// `checkpoint.<n>`.
pub use crate::data::builds::CHECKPOINT;
/// The `kind` of a `transformers` `generation_config.json`.
pub use crate::data::builds::GENERATION_CONFIG_JSON;
/// The `kind` of a `transformers` `tokenizer_config.json`.
pub use crate::data::builds::TOKENIZER_CONFIG_JSON;
/// The `kind` of a `transformers` `tokenizer.json`.
pub use crate::data::builds::TOKENIZER_JSON;
/// The `kind` of a `config.json`.
pub use crate::data::resources::JSON;

/// What the llama kit's loader implements, as a build catalog's contract:
/// `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const LLAMA_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's loader implements, by its name in the built-in
/// catalog's `$contracts`: the kit's `catalog:` rows are its builds.
pub const LLAMA_CATALOG_CONTRACT: &str = "llama-lm";

/// The name [`default_llama_factory`] loads when a caller names none.
pub const DEFAULT_LLAMA_MODEL: &str = "meta/llama/llama-3.2-1b-instruct";

/// Llama's compiled-in providers: the catalog provider, over
/// the builds of the kit's contract in the process catalog
/// ([`default_lm_providers`] of [`LlamaConstructConfig`]).
pub fn default_llama_providers() -> Vec<Arc<dyn BuildProvider>> {
    default_lm_providers::<LlamaConstructConfig>()
}

/// Llama's factory over [`default_llama_providers`], building through
/// [`LlamaConstructConfig`]: [`default_lm_factory`] of it.
///
/// [`load_construct`](BuildFactory::load_construct) with
/// `"[provider:]name"` is the whole pathway from a name to a
/// [`LlamaConstruct`](crate::kits::language::generation::llama::LlamaConstruct).
///
/// # Errors
/// As [`BuildFactory::with_providers`], if two of the defaults share a
/// name, which the tests pin they do not.
pub fn default_llama_factory() -> BunsenResult<BuildFactory<LlamaConstructConfig>> {
    default_lm_factory::<LlamaConstructConfig>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::{
            builds::CONFIG,
            resources::{
                SAFETENSORS,
                SAFETENSORS_INDEX,
            },
        },
        kits::support::{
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
        support::testing::testdata,
    };

    /// The kit's rows: the builds of the built-in catalog's `llama.yml`
    /// (from `validation/catalog_builder/probe_contracts/llama.yml`).
    const NAMES: [&str; 14] = [
        "llama-2-7b",
        "llama-2-7b-chat",
        "llama-2-13b",
        "llama-2-13b-chat",
        "llama-3-8b",
        "llama-3-8b-instruct",
        "llama-3.1-8b",
        "llama-3.1-8b-instruct",
        "llama-3.2-1b",
        "llama-3.2-1b-instruct",
        "llama-3.2-3b",
        "llama-3.2-3b-instruct",
        "llama-guard-3-1b",
        "llama-guard-3-8b",
    ];

    /// The factory lists every row, catalog first; every file of every row
    /// is pinned to one URL; the default model is one of the rows.
    #[test]
    fn test_rows_are_pinned() {
        assert_lm_rows(
            &default_llama_factory().unwrap(),
            "meta/llama",
            &NAMES,
            &[CONFIG, TOKENIZER, TOKENIZER_CONFIG, GENERATION_CONFIG],
            None,
        );
    }

    /// Each row's `config.json`, committed under `testdata/llama/` at the
    /// row's digest, is the pinned one and reads as the kit's config.
    #[test]
    fn test_the_committed_configs_are_the_pinned_ones() {
        assert_committed_configs(
            &default_llama_factory().unwrap(),
            &NAMES,
            &testdata!("llama"),
        );
    }

    /// `contract.yml` loads as a base catalog's contracts, and its slots are
    /// the resource keys the loader reads, of the kinds it reads them as.
    #[test]
    fn test_the_contract_is_the_loaders() {
        assert_contract_slots(
            LLAMA_CONTRACT,
            LLAMA_CATALOG_CONTRACT,
            &[
                format!("{CHECKPOINT} [{SAFETENSORS}, {SAFETENSORS_INDEX}]"),
                format!("{CONFIG} [{JSON}]"),
                format!("{GENERATION_CONFIG} [{GENERATION_CONFIG_JSON}]"),
                format!("{TOKENIZER} [{TOKENIZER_JSON}]"),
                format!("{TOKENIZER_CONFIG} [{TOKENIZER_CONFIG_JSON}]"),
            ],
        );
    }
}
