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

/// The `OLMo` kit's compiled-in Olmicro providers, in search order: the catalog
/// provider, then `hf:org/repo`, a Hugging Face repo in a `transformers`
/// Olmicro's layout (its safetensors checkpoint, one file or shards, and its
/// `config.json`), with its
/// [`TOKENIZER`](crate::kits::support::construct::TOKENIZER) and
/// [`TOKENIZER_CONFIG`](crate::kits::support::construct::TOKENIZER_CONFIG)
/// files when it has them.
pub fn default_olmicro_providers() -> Vec<Arc<dyn BuildProvider>> {
    vec![
        Arc::new(crate::data::catalog::ProcessCatalog::expect_provider(
            OLMICRO_CATALOG_CONTRACT,
        )),
        Arc::new(
            crate::kits::support::pretrained::transformers_lm_hf_provider(
                false,
                "a `transformers` Olmicro's layout",
            ),
        ),
    ]
}

/// The `OLMo` kit's Olmicro factory over [`default_olmicro_providers`],
/// building through [`OlmicroConstructConfig`].
///
/// # Errors
/// As [`BuildFactory::with_providers`], if two of the defaults share a
/// name, which the tests pin they do not.
pub fn default_olmicro_factory() -> BunsenResult<BuildFactory<OlmicroConstructConfig>> {
    BuildFactory::new().with_providers(default_olmicro_providers())
}

/// The contract the kit's `OLMoE` loader implements, by its name in the
/// built-in catalog's `$contracts`: its `catalog:` rows are its builds.
pub const OLMOE_CATALOG_CONTRACT: &str = "olmoe-lm";

/// The `OLMoE` name [`default_olmoe_factory`] loads when a caller names none:
/// the 0125 release's chat model, what `bunsen-tool language chat --family
/// olmo` runs.
pub const DEFAULT_OLMOE_MODEL: &str = "allenai/olmoe/olmoe-1b-7b-0125-instruct";

/// The `OLMo` kit's compiled-in `OLMoE` providers, in search order: the
/// catalog provider, then `hf:org/repo`, a Hugging Face repo in a
/// `transformers` `OLMoE`'s layout (its safetensors checkpoint, one file or
/// shards, and its `config.json`), with its
/// [`TOKENIZER`](crate::kits::support::construct::TOKENIZER),
/// [`TOKENIZER_CONFIG`](crate::kits::support::construct::TOKENIZER_CONFIG) and
/// [`GENERATION_CONFIG`](crate::kits::support::construct::GENERATION_CONFIG)
/// files when it has them.
pub fn default_olmoe_providers() -> Vec<Arc<dyn BuildProvider>> {
    vec![
        Arc::new(crate::data::catalog::ProcessCatalog::expect_provider(
            OLMOE_CATALOG_CONTRACT,
        )),
        Arc::new(
            crate::kits::support::pretrained::transformers_lm_hf_provider(
                false,
                "transformers' `OlmoeForCausalLM` layout",
            ),
        ),
    ]
}

/// The `OLMo` kit's `OLMoE` factory over [`default_olmoe_providers`],
/// building through [`OlmoeConstructConfig`].
///
/// # Errors
/// As [`BuildFactory::with_providers`], if two of the defaults share a
/// name, which the tests pin they do not.
pub fn default_olmoe_factory() -> BunsenResult<BuildFactory<OlmoeConstructConfig>> {
    BuildFactory::new().with_providers(default_olmoe_providers())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::{
        data::builds::CONFIG,
        kits::support::construct::{
            GENERATION_CONFIG,
            TOKENIZER,
            TOKENIZER_CONFIG,
        },
    };

    /// The rows, by name, every file pinned to one URL on Ai2's repos, each
    /// row with its config and tokenizer files and its checkpoint, and its
    /// training checkpoints as revisions.
    #[test]
    fn test_rows_are_pinned() {
        let factory = default_olmicro_factory().unwrap();
        crate::kits::support::pretrained::testing::assert_catalog_then_hf(&factory);
        // The builds of the built-in catalog's `olmo.yml` (from
        // `validation/catalog_builder/probe_contracts/olmo.yml`).
        let names = [
            "olmicro-275m-base",
            "olmicro-450m-base",
            "olmicro-810m-base",
            "olmicro-1.4b-base",
            "olmicro-2.7b-base",
        ];
        assert_eq!(
            factory.ids(),
            names
                .iter()
                .map(|n| format!("catalog:allenai/olmicro/{n}"))
                .collect::<Vec<_>>()
        );
        crate::kits::support::pretrained::testing::assert_rows_pinned(
            &factory,
            &[CONFIG, TOKENIZER, TOKENIZER_CONFIG, CHECKPOINT],
            Some("/allenai/olmicro-"),
        );
        assert_eq!(
            factory.lookup(DEFAULT_OLMICRO_MODEL).unwrap().1.name,
            "allenai/olmicro/olmicro-275m-base"
        );
    }

    /// The `OLMoE` rows, by name, every file pinned to one URL on Ai2's repos,
    /// each row with its config, tokenizer and generation files and its
    /// checkpoint's shards.
    #[test]
    fn test_olmoe_rows_are_pinned() {
        let factory = default_olmoe_factory().unwrap();
        crate::kits::support::pretrained::testing::assert_catalog_then_hf(&factory);
        let names = [
            "olmoe-1b-7b-0924",
            "olmoe-1b-7b-0924-sft",
            "olmoe-1b-7b-0924-instruct",
            "olmoe-1b-7b-0125",
            "olmoe-1b-7b-0125-dpo",
            "olmoe-1b-7b-0125-instruct",
        ];
        assert_eq!(
            factory.ids(),
            names
                .iter()
                .map(|n| format!("catalog:allenai/olmoe/{n}"))
                .collect::<Vec<_>>()
        );
        crate::kits::support::pretrained::testing::assert_rows_pinned(
            &factory,
            &[CONFIG, TOKENIZER, TOKENIZER_CONFIG, GENERATION_CONFIG],
            Some("/allenai/OLMoE-1B-7B-"),
        );
        assert_eq!(
            factory.lookup(DEFAULT_OLMOE_MODEL).unwrap().1.name,
            DEFAULT_OLMOE_MODEL
        );
    }

    /// `contract.yml` loads as a base catalog's contracts, and its slots are
    /// the resource keys the loaders read, of the kinds they read them as.
    #[test]
    fn test_the_contract_is_the_loaders() {
        use crate::{
            data::resources::{
                SAFETENSORS,
                SAFETENSORS_INDEX,
            },
            kits::support::pretrained::catalog_contracts::testing::contract_lines,
        };
        assert_eq!(
            contract_lines(OLMO_CONTRACT),
            [
                format!("olmicro-lm: {CHECKPOINT} [{SAFETENSORS}, {SAFETENSORS_INDEX}]"),
                format!("olmicro-lm: {CONFIG} [json]"),
                format!("olmicro-lm: {TOKENIZER} [{TOKENIZER_JSON}]"),
                format!("olmicro-lm: {TOKENIZER_CONFIG} [{TOKENIZER_CONFIG_JSON}]"),
                format!("olmoe-lm: {CHECKPOINT} [{SAFETENSORS}, {SAFETENSORS_INDEX}]"),
                format!("olmoe-lm: {CONFIG} [json]"),
                format!("olmoe-lm: {GENERATION_CONFIG} [{GENERATION_CONFIG_JSON}]"),
                format!("olmoe-lm: {TOKENIZER} [{TOKENIZER_JSON}]"),
                format!("olmoe-lm: {TOKENIZER_CONFIG} [{TOKENIZER_CONFIG_JSON}]"),
            ]
        );
    }
}
