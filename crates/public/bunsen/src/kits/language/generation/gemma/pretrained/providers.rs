//! # Gemma pretrained providers and factory
use alloc::sync::Arc;

use super::GemmaConstructConfig;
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

/// The Gemma kit's name: its rows' `kit` tag.
pub const GEMMA_KIT: &str = "gemma";

/// The `kind` of a `chat_template.jinja`.
pub use crate::data::builds::CHAT_TEMPLATE_JINJA;
/// The key of the checkpoint in a Gemma resource set: one
/// `model.safetensors`, or `checkpoint.index` and its shards
/// `checkpoint.<n>`.
pub use crate::data::builds::CHECKPOINT;
/// The `kind` of a `transformers` `generation_config.json`.
pub use crate::data::builds::GENERATION_CONFIG_JSON;
/// The `kind` of a `transformers` `tokenizer_config.json`.
pub use crate::data::builds::TOKENIZER_CONFIG_JSON;
/// The `kind` of a `transformers` `tokenizer.json`.
pub use crate::data::builds::TOKENIZER_JSON;

/// What the gemma kit's loader implements, as a build catalog's contract:
/// `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const GEMMA_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's loader implements, by its name in the built-in
/// catalog's `$contracts`: the kit's `catalog:` rows are its builds.
pub const GEMMA_CATALOG_CONTRACT: &str = "gemma-lm";

/// The built-in catalog's template class at the root of every Gemma build's
/// chain (the instruction-tuned ones' `gemma-chat` bases on it).
pub const GEMMA_TEMPLATE_CLASS: &str = "gemma/gemma/gemma";

/// The name [`default_gemma_factory`] loads when a caller names none.
pub const DEFAULT_GEMMA_MODEL: &str = "gemma/gemma/gemma-3-1b-it";

/// Gemma's compiled-in providers: the catalog provider, over
/// the builds of the kit's contract in the process catalog
/// ([`default_lm_providers`] of [`GemmaConstructConfig`]).
pub fn default_gemma_providers() -> Vec<Arc<dyn BuildProvider>> {
    default_lm_providers::<GemmaConstructConfig>()
}

/// Gemma's factory over [`default_gemma_providers`], building through
/// [`GemmaConstructConfig`]: [`default_lm_factory`] of it.
///
/// # Errors
/// As [`BuildFactory::with_providers`], if two of the defaults share a
/// name, which the tests pin they do not.
pub fn default_gemma_factory() -> BunsenResult<BuildFactory<GemmaConstructConfig>> {
    default_lm_factory::<GemmaConstructConfig>()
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

    /// The rows, by name, every file pinned to one URL on its mirror, each
    /// row with its config, tokenizer and generation files.
    #[test]
    fn test_rows_are_pinned() {
        // The builds of the built-in catalog's `gemma.yml` (from
        // `validation/catalog_builder/probe_contracts/gemma.yml`).
        let names = [
            "gemma-3-270m",
            "gemma-3-270m-it",
            "gemma-3-1b-pt",
            "gemma-3-1b-it",
            "gemma-3-4b-pt",
            "gemma-3-4b-it",
            "gemma-2-2b",
            "gemma-2-2b-it",
            "gemma-2-9b",
            "gemma-2-9b-it",
            "gemma-2b",
            "gemma-2b-it",
            "gemma-7b",
            "gemma-7b-it",
        ];
        assert_lm_rows(
            &default_gemma_factory().unwrap(),
            "gemma/gemma",
            &names,
            &[CONFIG, TOKENIZER, TOKENIZER_CONFIG, GENERATION_CONFIG],
            Some("/unsloth/"),
        );
    }

    /// `contract.yml` loads as a base catalog's contracts, and its slots are
    /// the resource keys the loader reads, of the kinds it reads them as.
    #[test]
    fn test_the_contract_is_the_loaders() {
        assert_contract_slots(
            GEMMA_CONTRACT,
            GEMMA_CATALOG_CONTRACT,
            &[
                format!("{CHAT_TEMPLATE}? [{CHAT_TEMPLATE_JINJA}]"),
                format!("{CHECKPOINT} [{SAFETENSORS}, {SAFETENSORS_INDEX}]"),
                format!("{CONFIG} [json]"),
                format!("{GENERATION_CONFIG} [{GENERATION_CONFIG_JSON}]"),
                format!("{TOKENIZER} [{TOKENIZER_JSON}]"),
                format!("{TOKENIZER_CONFIG} [{TOKENIZER_CONFIG_JSON}]"),
            ],
        );
    }
}
