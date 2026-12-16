//! # Qwen3.5 pretrained providers and factory
use alloc::sync::Arc;

use super::Qwen3_5ConstructConfig;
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

/// The Qwen3.5 kit's name: its rows' `kit` tag.
pub const QWEN3_5_KIT: &str = "qwen3_5";

/// The `kind` of a `chat_template.jinja`.
pub use crate::data::builds::CHAT_TEMPLATE_JINJA;
/// The key of the checkpoint in a Qwen3.5 resource set: one
/// `model.safetensors`, or `checkpoint.index` and its shards
/// `checkpoint.<n>`.
pub use crate::data::builds::CHECKPOINT;
/// The `kind` of a `transformers` `generation_config.json`.
pub use crate::data::builds::GENERATION_CONFIG_JSON;
/// The `kind` of a `transformers` `tokenizer_config.json`.
pub use crate::data::builds::TOKENIZER_CONFIG_JSON;
/// The `kind` of a `transformers` `tokenizer.json`.
pub use crate::data::builds::TOKENIZER_JSON;

/// What the `qwen3_5` kit's loader implements, as a build catalog's contract:
/// `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const QWEN3_5_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's loader implements, by its name in the built-in
/// catalog's `$contracts`: the kit's `catalog:` rows are its builds.
pub const QWEN3_5_CATALOG_CONTRACT: &str = "qwen3.5-lm";

/// The name [`default_qwen3_5_factory`] loads when a caller names none.
pub const DEFAULT_QWEN3_5_MODEL: &str = "qwen/qwen3.5/qwen3.5-0.8b";

/// Qwen3.5's compiled-in providers: the catalog provider, over
/// the builds of the kit's contract in the process catalog
/// ([`default_lm_providers`] of [`Qwen3_5ConstructConfig`]).
pub fn default_qwen3_5_providers() -> Vec<Arc<dyn BuildProvider>> {
    default_lm_providers::<Qwen3_5ConstructConfig>()
}

/// Qwen3.5's factory over [`default_qwen3_5_providers`], building through
/// [`Qwen3_5ConstructConfig`]: [`default_lm_factory`] of it.
///
/// # Errors
/// As [`BuildFactory::with_providers`], if two of the defaults share a
/// name, which the tests pin they do not.
pub fn default_qwen3_5_factory() -> BunsenResult<BuildFactory<Qwen3_5ConstructConfig>> {
    default_lm_factory::<Qwen3_5ConstructConfig>()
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
                CHAT_TEMPLATE,
                GENERATION_CONFIG,
                TOKENIZER,
                TOKENIZER_CONFIG,
            },
            pretrained::{
                catalog_contracts::testing::assert_contract_slots,
                testing::assert_lm_rows,
            },
        },
    };

    /// The rows, by name, every file pinned to one URL on Qwen's repo, each
    /// row with its config and tokenizer files and its checkpoint's index,
    /// and a chat row with its chat template.
    #[test]
    fn test_rows_are_pinned() {
        // The builds of the built-in catalog's `qwen3.5.yml` (from
        // `validation/catalog_builder/probe_contracts/qwen3.5.yml`).
        let names = [
            "qwen3.5-0.8b",
            "qwen3.5-0.8b-base",
            "qwen3.5-2b",
            "qwen3.5-2b-base",
            "qwen3.5-4b",
            "qwen3.5-4b-base",
            "qwen3.5-9b",
            "qwen3.5-9b-base",
            "qwen3.5-27b",
            "qwen3.5-35b-a3b",
            "qwen3.5-35b-a3b-base",
            "qwen3.5-122b-a10b",
            "qwen3.5-397b-a17b",
        ];
        let rows = assert_lm_rows(
            &default_qwen3_5_factory().unwrap(),
            "qwen/qwen3.5",
            &names,
            &[CONFIG, TOKENIZER, TOKENIZER_CONFIG, "checkpoint.index"],
            Some("/Qwen/Qwen3.5-"),
        );
        for (name, row) in rows {
            assert_eq!(
                row.resource_set().get(CHAT_TEMPLATE).is_some(),
                !name.ends_with("-base"),
                "{name}: a chat row's template"
            );
        }
    }

    /// `contract.yml` loads as a base catalog's contracts, and its slots are
    /// the resource keys the loader reads, of the kinds it reads them as.
    #[test]
    fn test_the_contract_is_the_loaders() {
        assert_contract_slots(
            QWEN3_5_CONTRACT,
            QWEN3_5_CATALOG_CONTRACT,
            &[
                format!("{CHAT_TEMPLATE}? [{CHAT_TEMPLATE_JINJA}]"),
                format!("{CHECKPOINT} [{SAFETENSORS}, {SAFETENSORS_INDEX}]"),
                format!("{CONFIG} [json]"),
                format!("{GENERATION_CONFIG}? [{GENERATION_CONFIG_JSON}]"),
                format!("{TOKENIZER} [{TOKENIZER_JSON}]"),
                format!("{TOKENIZER_CONFIG} [{TOKENIZER_CONFIG_JSON}]"),
            ],
        );
    }
}
