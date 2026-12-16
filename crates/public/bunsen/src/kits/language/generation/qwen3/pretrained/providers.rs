//! # Qwen3 pretrained providers and factory
use alloc::sync::Arc;

use super::Qwen3ConstructConfig;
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

/// The Qwen3 kit's name: its rows' `kit` tag.
pub const QWEN3_KIT: &str = "qwen3";

/// The key of the checkpoint in a Qwen3 resource set: one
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

/// What the qwen3 kit's loader implements, as a build catalog's contract:
/// `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const QWEN3_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's loader implements, by its name in the built-in
/// catalog's `$contracts`: the kit's `catalog:` rows are its builds.
pub const QWEN3_CATALOG_CONTRACT: &str = "qwen3-lm";

/// The name [`default_qwen3_factory`] loads when a caller names none.
pub const DEFAULT_QWEN3_MODEL: &str = "qwen/qwen3/qwen3-0.6b";

/// Qwen3's compiled-in providers: the catalog provider, over
/// the builds of the kit's contract in the process catalog
/// ([`default_lm_providers`] of [`Qwen3ConstructConfig`]).
pub fn default_qwen3_providers() -> Vec<Arc<dyn BuildProvider>> {
    default_lm_providers::<Qwen3ConstructConfig>()
}

/// Qwen3's factory over [`default_qwen3_providers`], building through
/// [`Qwen3ConstructConfig`]: [`default_lm_factory`] of it.
///
/// [`load_construct`](BuildFactory::load_construct) with
/// `"[provider:]name"` is the whole pathway from a name to a
/// [`Qwen3Construct`](crate::kits::language::generation::qwen3::Qwen3Construct).
///
/// # Errors
/// As [`BuildFactory::with_providers`], if two of the defaults share a
/// name, which the tests pin they do not.
pub fn default_qwen3_factory() -> BunsenResult<BuildFactory<Qwen3ConstructConfig>> {
    default_lm_factory::<Qwen3ConstructConfig>()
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

    /// The kit's rows: the builds of the built-in catalog's `qwen3.yml`
    /// (from `validation/catalog_builder/probe_contracts/qwen3.yml`).
    const NAMES: [&str; 21] = [
        "qwen3-0.6b",
        "qwen3-0.6b-base",
        "qwen3-1.7b",
        "qwen3-1.7b-base",
        "qwen3-4b",
        "qwen3-4b-base",
        "qwen3-4b-instruct-2507",
        "qwen3-4b-thinking-2507",
        "qwen3-8b",
        "qwen3-8b-base",
        "qwen3-30b-a3b",
        "qwen3-30b-a3b-base",
        "qwen3-30b-a3b-instruct-2507",
        "qwen3-30b-a3b-thinking-2507",
        "qwen3-coder-30b-a3b-instruct",
        "qwen3-235b-a22b",
        "qwen3-coder-480b-a35b-instruct",
        "qwen3-4b-saferl",
        "qwen3guard-gen-0.6b",
        "qwen3guard-gen-4b",
        "qwen3guard-gen-8b",
    ];

    /// The factory lists every row, catalog first; every file of every row
    /// is pinned to one URL; the default model is one of the rows.
    #[test]
    fn test_rows_are_pinned() {
        assert_lm_rows(
            &default_qwen3_factory().unwrap(),
            "qwen/qwen3",
            &NAMES,
            &[CONFIG, TOKENIZER, TOKENIZER_CONFIG, GENERATION_CONFIG],
            None,
        );
    }

    /// Each row's `config.json`, committed under `testdata/qwen3/` at the
    /// row's digest, is the pinned one and reads as the kit's config.
    #[test]
    fn test_the_committed_configs_are_the_pinned_ones() {
        assert_committed_configs(
            &default_qwen3_factory().unwrap(),
            &NAMES,
            &testdata!("qwen3"),
        );
    }

    /// `contract.yml` loads as a base catalog's contracts, and its slots are
    /// the resource keys the loader reads, of the kinds it reads them as.
    #[test]
    fn test_the_contract_is_the_loaders() {
        assert_contract_slots(
            QWEN3_CONTRACT,
            QWEN3_CATALOG_CONTRACT,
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
