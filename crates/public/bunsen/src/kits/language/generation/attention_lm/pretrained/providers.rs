//! # Attention language model pretrained providers and factories
use alloc::sync::Arc;

use super::{
    LlamaConstructConfig,
    OlmoeConstructConfig,
    Qwen3ConstructConfig,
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

/// The attention language model kit's name: its rows' `kit` tag, every
/// layout's loader's.
pub const ATTENTION_LM_KIT: &str = "attention_lm";

/// The key of the checkpoint in an attention language model's resource set:
/// one `model.safetensors`, or `checkpoint.index` and its shards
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

/// What the attention LM kit's loaders implement, as a build catalog's
/// contracts, one per upstream layout: `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const ATTENTION_LM_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's Llama loader implements, by its name in the
/// built-in catalog's `$contracts`: its `catalog:` rows are its builds.
pub const LLAMA_CATALOG_CONTRACT: &str = "llama-lm";

/// The name [`default_llama_factory`] loads when a caller names none.
pub const DEFAULT_LLAMA_MODEL: &str = "meta/llama/llama-3.2-1b-instruct";

/// Llama's compiled-in providers: the catalog provider, over
/// the builds of its contract in the process catalog
/// ([`default_lm_providers`] of [`LlamaConstructConfig`]).
pub fn default_llama_providers() -> Vec<Arc<dyn BuildProvider>> {
    default_lm_providers::<LlamaConstructConfig>()
}

/// Llama's factory over [`default_llama_providers`], building through
/// [`LlamaConstructConfig`]: [`default_lm_factory`] of it.
///
/// [`load_construct`](BuildFactory::load_construct) with
/// `"[provider:]name"` is the whole pathway from a name to an
/// [`AttentionLmConstruct`](crate::kits::language::generation::attention_lm::AttentionLmConstruct).
///
/// # Panics
/// When two of the defaults share a name: a bunsen bug, which the kit's tests
/// rule out.
pub fn default_llama_factory() -> BuildFactory<LlamaConstructConfig> {
    default_lm_factory::<LlamaConstructConfig>()
}

/// The contract the kit's Qwen3 loader implements, by its name in the
/// built-in catalog's `$contracts`: its `catalog:` rows are its builds.
pub const QWEN3_CATALOG_CONTRACT: &str = "qwen3-lm";

/// The name [`default_qwen3_factory`] loads when a caller names none.
pub const DEFAULT_QWEN3_MODEL: &str = "qwen/qwen3/qwen3-0.6b";

/// Qwen3's compiled-in providers: the catalog provider, over
/// the builds of its contract in the process catalog
/// ([`default_lm_providers`] of [`Qwen3ConstructConfig`]).
pub fn default_qwen3_providers() -> Vec<Arc<dyn BuildProvider>> {
    default_lm_providers::<Qwen3ConstructConfig>()
}

/// Qwen3's factory over [`default_qwen3_providers`], building through
/// [`Qwen3ConstructConfig`]: [`default_lm_factory`] of it.
///
/// [`load_construct`](BuildFactory::load_construct) with
/// `"[provider:]name"` is the whole pathway from a name to an
/// [`AttentionLmConstruct`](crate::kits::language::generation::attention_lm::AttentionLmConstruct).
///
/// # Panics
/// When two of the defaults share a name: a bunsen bug, which the kit's tests
/// rule out.
pub fn default_qwen3_factory() -> BuildFactory<Qwen3ConstructConfig> {
    default_lm_factory::<Qwen3ConstructConfig>()
}

/// The contract the kit's `OLMoE` loader implements, by its name in the
/// built-in catalog's `$contracts`: its `catalog:` rows are its builds.
pub const OLMOE_CATALOG_CONTRACT: &str = "olmoe-lm";

/// The `OLMoE` name [`default_olmoe_factory`] loads when a caller names none:
/// the 0125 release's chat model, what `bunsen-tool language chat --family
/// olmo` runs.
pub const DEFAULT_OLMOE_MODEL: &str = "allenai/olmoe/olmoe-1b-7b-0125-instruct";

/// `OLMoE`'s compiled-in providers: the catalog provider, over
/// the builds of its contract in the process catalog
/// ([`default_lm_providers`] of [`OlmoeConstructConfig`]).
pub fn default_olmoe_providers() -> Vec<Arc<dyn BuildProvider>> {
    default_lm_providers::<OlmoeConstructConfig>()
}

/// `OLMoE`'s factory over [`default_olmoe_providers`],
/// building through [`OlmoeConstructConfig`]: [`default_lm_factory`] of it.
///
/// # Panics
/// When two of the defaults share a name: a bunsen bug, which the kit's tests
/// rule out.
pub fn default_olmoe_factory() -> BuildFactory<OlmoeConstructConfig> {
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
                testing::{
                    assert_committed_configs,
                    assert_lm_rows,
                },
            },
        },
        support::testing::testdata,
    };

    /// The Llama rows: the builds of the built-in catalog's `llama.yml`
    /// (from `validation/catalog_builder/probe_contracts/llama.yml`).
    const LLAMA_NAMES: [&str; 14] = [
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

    /// The Qwen3 rows: the builds of the built-in catalog's `qwen3.yml`
    /// (from `validation/catalog_builder/probe_contracts/qwen3.yml`).
    const QWEN3_NAMES: [&str; 21] = [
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
    fn test_llama_rows_are_pinned() {
        assert_lm_rows(
            &default_llama_factory(),
            "meta/llama",
            &LLAMA_NAMES,
            &[CONFIG, TOKENIZER, TOKENIZER_CONFIG, GENERATION_CONFIG],
            None,
        );
    }

    /// Each row's `config.json`, committed under `testdata/llama/` at the
    /// row's digest, is the pinned one and reads as the kit's config.
    #[test]
    fn test_the_committed_llama_configs_are_the_pinned_ones() {
        assert_committed_configs(&default_llama_factory(), &LLAMA_NAMES, &testdata!("llama"));
    }

    /// The factory lists every row, catalog first; every file of every row
    /// is pinned to one URL; the default model is one of the rows.
    #[test]
    fn test_qwen3_rows_are_pinned() {
        assert_lm_rows(
            &default_qwen3_factory(),
            "qwen/qwen3",
            &QWEN3_NAMES,
            &[CONFIG, TOKENIZER, TOKENIZER_CONFIG, GENERATION_CONFIG],
            None,
        );
    }

    /// Each row's `config.json`, committed under `testdata/qwen3/` at the
    /// row's digest, is the pinned one and reads as the kit's config.
    #[test]
    fn test_the_committed_qwen3_configs_are_the_pinned_ones() {
        assert_committed_configs(&default_qwen3_factory(), &QWEN3_NAMES, &testdata!("qwen3"));
    }

    /// The `OLMoE` rows, by name, every file pinned to one URL on Ai2's repos,
    /// each row with its config, tokenizer and generation files and its
    /// checkpoint's shards.
    #[test]
    fn test_olmoe_rows_are_pinned() {
        assert_lm_rows(
            &default_olmoe_factory(),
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

    /// `contract.yml` loads as a base catalog's contracts, three of them,
    /// and each one's slots are the resource keys its loader reads, of the
    /// kinds it reads them as.
    #[test]
    fn test_the_contract_is_the_loaders() {
        let slots = [
            format!("{CHECKPOINT} [{SAFETENSORS}, {SAFETENSORS_INDEX}]"),
            format!("{CONFIG} [{JSON}]"),
            format!("{GENERATION_CONFIG} [{GENERATION_CONFIG_JSON}]"),
            format!("{TOKENIZER} [{TOKENIZER_JSON}]"),
            format!("{TOKENIZER_CONFIG} [{TOKENIZER_CONFIG_JSON}]"),
        ];
        for contract in [
            LLAMA_CATALOG_CONTRACT,
            QWEN3_CATALOG_CONTRACT,
            OLMOE_CATALOG_CONTRACT,
        ] {
            assert_contract_slots(ATTENTION_LM_CONTRACT, contract, &slots);
        }
        assert_eq!(
            contract_lines(ATTENTION_LM_CONTRACT).len(),
            15,
            "the three contracts' slots"
        );
    }
}
