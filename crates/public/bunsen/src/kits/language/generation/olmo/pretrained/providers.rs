//! # `OLMo` pretrained providers and factory
use alloc::sync::Arc;

use super::{
    OlmicroConstructConfig,
    OlmoeConstructConfig,
};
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
/// # Errors
/// As [`BuildFactory::with_providers`], if two of the defaults share a
/// name, which the tests pin they do not.
pub fn default_olmicro_factory() -> BunsenResult<BuildFactory<OlmicroConstructConfig>> {
    default_lm_factory::<OlmicroConstructConfig>()
}

/// The contract the kit's `OLMoE` loader implements, by its name in the
/// built-in catalog's `$contracts`: its `catalog:` rows are its builds.
pub const OLMOE_CATALOG_CONTRACT: &str = "olmoe-lm";

/// The `OLMoE` name [`default_olmoe_factory`] loads when a caller names none:
/// the 0125 release's chat model, what `bunsen-tool language chat --family
/// olmo` runs.
pub const DEFAULT_OLMOE_MODEL: &str = "allenai/olmoe/olmoe-1b-7b-0125-instruct";

/// The `OLMo` kit's compiled-in `OLMoE` providers: the catalog provider, over
/// the builds of the kit's contract in the process catalog
/// ([`default_lm_providers`] of [`OlmoeConstructConfig`]).
pub fn default_olmoe_providers() -> Vec<Arc<dyn BuildProvider>> {
    default_lm_providers::<OlmoeConstructConfig>()
}

/// The `OLMo` kit's `OLMoE` factory over [`default_olmoe_providers`],
/// building through [`OlmoeConstructConfig`]: [`default_lm_factory`] of it.
///
/// # Errors
/// As [`BuildFactory::with_providers`], if two of the defaults share a
/// name, which the tests pin they do not.
pub fn default_olmoe_factory() -> BunsenResult<BuildFactory<OlmoeConstructConfig>> {
    default_lm_factory::<OlmoeConstructConfig>()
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
                catalog_contracts::testing::{
                    assert_contract_slots,
                    contract_lines,
                },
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
            &default_olmicro_factory().unwrap(),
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

    /// The `OLMoE` rows, by name, every file pinned to one URL on Ai2's repos,
    /// each row with its config, tokenizer and generation files and its
    /// checkpoint's shards.
    #[test]
    fn test_olmoe_rows_are_pinned() {
        assert_lm_rows(
            &default_olmoe_factory().unwrap(),
            "allenai/olmoe",
            &[
                "olmoe-1b-7b-0924",
                "olmoe-1b-7b-0924-sft",
                "olmoe-1b-7b-0924-instruct",
                "olmoe-1b-7b-0125",
                "olmoe-1b-7b-0125-dpo",
                "olmoe-1b-7b-0125-instruct",
            ],
            &[CONFIG, TOKENIZER, TOKENIZER_CONFIG, GENERATION_CONFIG],
            Some("/allenai/OLMoE-1B-7B-"),
        );
    }

    /// `contract.yml` loads as a base catalog's contracts, two of them, and
    /// each one's slots are the resource keys its loader reads, of the kinds
    /// it reads them as.
    #[test]
    fn test_the_contract_is_the_loaders() {
        let checkpoint = format!("{CHECKPOINT} [{SAFETENSORS}, {SAFETENSORS_INDEX}]");
        let config = format!("{CONFIG} [json]");
        let tokenizer = format!("{TOKENIZER} [{TOKENIZER_JSON}]");
        let tokenizer_config = format!("{TOKENIZER_CONFIG} [{TOKENIZER_CONFIG_JSON}]");
        assert_contract_slots(
            OLMO_CONTRACT,
            OLMICRO_CATALOG_CONTRACT,
            &[
                checkpoint.clone(),
                config.clone(),
                tokenizer.clone(),
                tokenizer_config.clone(),
            ],
        );
        assert_contract_slots(
            OLMO_CONTRACT,
            OLMOE_CATALOG_CONTRACT,
            &[
                checkpoint,
                config,
                format!("{GENERATION_CONFIG} [{GENERATION_CONFIG_JSON}]"),
                tokenizer,
                tokenizer_config,
            ],
        );
        assert_eq!(
            contract_lines(OLMO_CONTRACT).len(),
            9,
            "the two contracts' slots"
        );
    }
}
