//! # Hybrid language model pretrained providers and factories
use alloc::sync::Arc;

use super::{
    OlmicroConstructConfig,
    Qwen3_5ConstructConfig,
};
use crate::{
    data::builds::{
        BuildFactory,
        BuildProvider,
    },
    kits::support::pretrained::{
        default_lm_factory,
        default_lm_providers,
    },
};

/// The hybrid language model kit's name: its rows' `kit` tag, every
/// layout's loader's.
pub const HYBRID_LM_KIT: &str = "hybrid_lm";

/// The `kind` of a `chat_template.jinja`.
pub use crate::data::builds::CHAT_TEMPLATE_JINJA;
/// The key of the checkpoint in a hybrid language model's resource set: one
/// `model.safetensors`, or `checkpoint.index` and its shards
/// `checkpoint.<n>`.
pub use crate::data::builds::CHECKPOINT;
/// The `kind` of a `transformers` `generation_config.json`.
pub use crate::data::builds::GENERATION_CONFIG_JSON;
/// The `kind` of a `transformers` `tokenizer_config.json`.
pub use crate::data::builds::TOKENIZER_CONFIG_JSON;
/// The `kind` of a `transformers` `tokenizer.json`.
pub use crate::data::builds::TOKENIZER_JSON;

/// What the hybrid LM kit's loaders implement, as a build catalog's
/// contracts, one per upstream layout: `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const HYBRID_LM_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's Qwen3.5 loader implements, by its name in the
/// built-in catalog's `$contracts`: its `catalog:` rows are its builds.
pub const QWEN3_5_CATALOG_CONTRACT: &str = "qwen3.5-lm";

/// The name [`default_qwen3_5_factory`] loads when a caller names none.
pub const DEFAULT_QWEN3_5_MODEL: &str = "qwen/qwen3.5/qwen3.5-0.8b";

/// Qwen3.5's compiled-in providers: the catalog provider, over
/// the builds of its contract in the process catalog
/// ([`default_lm_providers`] of [`Qwen3_5ConstructConfig`]).
pub fn default_qwen3_5_providers() -> Vec<Arc<dyn BuildProvider>> {
    default_lm_providers::<Qwen3_5ConstructConfig>()
}

/// Qwen3.5's factory over [`default_qwen3_5_providers`], building through
/// [`Qwen3_5ConstructConfig`]: [`default_lm_factory`] of it.
///
/// [`load_construct`](BuildFactory::load_construct) with
/// `"[provider:]name"` is the whole pathway from a name to a
/// [`HybridLmConstruct`](crate::kits::language::generation::hybrid_lm::HybridLmConstruct).
///
/// # Panics
/// When two of the defaults share a name: a bunsen bug, which the kit's tests
/// rule out.
pub fn default_qwen3_5_factory() -> BuildFactory<Qwen3_5ConstructConfig> {
    default_lm_factory::<Qwen3_5ConstructConfig>()
}

/// The contract the kit's Olmicro loader implements, by its name in the
/// built-in catalog's `$contracts`: its `catalog:` rows are its builds.
pub const OLMICRO_CATALOG_CONTRACT: &str = "olmicro-lm";

/// The Olmicro name [`default_olmicro_factory`] loads when a caller names none.
pub const DEFAULT_OLMICRO_MODEL: &str = "allenai/olmicro/olmicro-275m-base";

/// Olmicro's compiled-in providers: the catalog provider, over
/// the builds of its contract in the process catalog
/// ([`default_lm_providers`] of [`OlmicroConstructConfig`]).
pub fn default_olmicro_providers() -> Vec<Arc<dyn BuildProvider>> {
    default_lm_providers::<OlmicroConstructConfig>()
}

/// Olmicro's factory over [`default_olmicro_providers`], building through
/// [`OlmicroConstructConfig`]: [`default_lm_factory`] of it.
///
/// # Panics
/// When two of the defaults share a name: a bunsen bug, which the kit's tests
/// rule out.
pub fn default_olmicro_factory() -> BuildFactory<OlmicroConstructConfig> {
    default_lm_factory::<OlmicroConstructConfig>()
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
                catalog_contracts::testing::{
                    assert_contract_slots,
                    contract_lines,
                },
                testing::assert_lm_rows,
            },
        },
    };

    /// The rows, by name, every file pinned to one URL on Qwen's repo, each
    /// row with its config and tokenizer files and its checkpoint's index,
    /// and a chat row with its chat template.
    #[test]
    fn test_qwen3_5_rows_are_pinned() {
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
            &default_qwen3_5_factory(),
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

    /// The Olmicro rows, by name, every file pinned to one URL on Ai2's repos,
    /// each row with its config and tokenizer files and its checkpoint, and
    /// its training checkpoints as revisions.
    #[test]
    fn test_olmicro_rows_are_pinned() {
        // The builds of the built-in catalog's `olmo.yml` (from
        // `validation/catalog_builder/probe_contracts/olmo.yml`).
        assert_lm_rows(
            &default_olmicro_factory(),
            "allenai/olmicro",
            &[
                "olmicro-275m-base",
                "olmicro-450m-base",
                "olmicro-810m-base",
                "olmicro-1.4b-base",
                "olmicro-2.7b-base",
            ],
            &[CONFIG, TOKENIZER, TOKENIZER_CONFIG, CHECKPOINT],
            Some("/allenai/olmicro-"),
        );
    }

    /// `contract.yml` loads as a base catalog's contracts, two of them, and
    /// each one's slots are the resource keys its loader reads, of the kinds
    /// it reads them as.
    #[test]
    fn test_the_contract_is_the_loaders() {
        assert_contract_slots(
            HYBRID_LM_CONTRACT,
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
        assert_contract_slots(
            HYBRID_LM_CONTRACT,
            OLMICRO_CATALOG_CONTRACT,
            &[
                format!("{CHECKPOINT} [{SAFETENSORS}, {SAFETENSORS_INDEX}]"),
                format!("{CONFIG} [json]"),
                format!("{TOKENIZER} [{TOKENIZER_JSON}]"),
                format!("{TOKENIZER_CONFIG} [{TOKENIZER_CONFIG_JSON}]"),
            ],
        );
        assert_eq!(
            contract_lines(HYBRID_LM_CONTRACT).len(),
            10,
            "the two contracts' slots"
        );
    }
}
