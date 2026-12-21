//! # `OLMo` pretrained providers and factory
use alloc::sync::Arc;

use super::OlmicroConstructConfig;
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

/// The `OLMo` kit's name: its rows' `kit` tag.
pub const OLMO_KIT: &str = "olmo";

/// The key of the checkpoint in an `OLMo` resource set: one
/// `model.safetensors`, or `checkpoint.index` and its shards
/// `checkpoint.<n>`.
pub use crate::data::builds::CHECKPOINT;
/// The `kind` of a `transformers` `generation_config.json`.
pub use crate::data::builds::GENERATION_CONFIG_JSON;
/// The `kind` of a `transformers` `tokenizer_config.json`.
pub use crate::data::builds::TOKENIZER_CONFIG_JSON;
/// The `kind` of a `transformers` `tokenizer.json`.
pub use crate::data::builds::TOKENIZER_JSON;

/// What the olmo kit's loader implements, as a build catalog's contract:
/// `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const OLMO_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's Olmicro loader implements, by its name in the
/// built-in catalog's `$contracts`: its `catalog:` rows are its builds.
pub const OLMICRO_CATALOG_CONTRACT: &str = "olmicro-lm";

/// The Olmicro name [`default_olmicro_factory`] loads when a caller names none.
pub const DEFAULT_OLMICRO_MODEL: &str = "allenai/olmicro/olmicro-275m-base";

/// The `OLMo` kit's compiled-in Olmicro providers: the catalog provider, over
/// the builds of the kit's contract in the process catalog
/// ([`default_lm_providers`] of [`OlmicroConstructConfig`]).
pub fn default_olmicro_providers() -> Vec<Arc<dyn BuildProvider>> {
    default_lm_providers::<OlmicroConstructConfig>()
}

/// The `OLMo` kit's Olmicro factory over [`default_olmicro_providers`],
/// building through [`OlmicroConstructConfig`]: [`default_lm_factory`] of
/// it.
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
                TOKENIZER,
                TOKENIZER_CONFIG,
            },
            pretrained::{
                catalog_contracts::testing::assert_contract_slots,
                testing::assert_lm_rows,
            },
        },
    };

    /// The rows, by name, every file pinned to one URL on Ai2's repos, each
    /// row with its config and tokenizer files and its checkpoint, and its
    /// training checkpoints as revisions.
    #[test]
    fn test_rows_are_pinned() {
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

    /// `contract.yml` loads as a base catalog's contracts, and its slots are
    /// the resource keys the loader reads, of the kinds it reads them as.
    #[test]
    fn test_the_contract_is_the_loaders() {
        assert_contract_slots(
            OLMO_CONTRACT,
            OLMICRO_CATALOG_CONTRACT,
            &[
                format!("{CHECKPOINT} [{SAFETENSORS}, {SAFETENSORS_INDEX}]"),
                format!("{CONFIG} [json]"),
                format!("{TOKENIZER} [{TOKENIZER_JSON}]"),
                format!("{TOKENIZER_CONFIG} [{TOKENIZER_CONFIG_JSON}]"),
            ],
        );
    }
}
