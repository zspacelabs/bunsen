//! # Llama pretrained providers and factory
use alloc::sync::Arc;

use super::LlamaConstructConfig;
use crate::{
    data::builds::{
        BuildFactory,
        BuildProvider,
    },
    errors::BunsenResult,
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

/// Llama's compiled-in providers, in search order: the catalog provider,
/// then `hf:org/repo`, a Hugging Face repo in `transformers`'
/// `LlamaForCausalLM` layout (its safetensors checkpoint, one file or
/// shards, and its `config.json`), with its [`TOKENIZER`](crate::kits::support::construct::TOKENIZER),
/// [`TOKENIZER_CONFIG`](crate::kits::support::construct::TOKENIZER_CONFIG) and [`GENERATION_CONFIG`](crate::kits::support::construct::GENERATION_CONFIG) files when it has them.
pub fn default_llama_providers() -> Vec<Arc<dyn BuildProvider>> {
    vec![
        Arc::new(crate::data::catalog::ProcessCatalog::expect_provider(
            LLAMA_CATALOG_CONTRACT,
        )),
        Arc::new(
            crate::kits::support::pretrained::transformers_lm_hf_provider(
                false,
                "transformers' `LlamaForCausalLM` layout",
            ),
        ),
    ]
}

/// Llama's factory over [`default_llama_providers`], building through
/// [`LlamaConstructConfig`].
///
/// [`load_construct`](BuildFactory::load_construct) with
/// `"[provider:]name"` is the whole pathway from a name to a
/// [`LlamaConstruct`](crate::kits::language::generation::llama::LlamaConstruct).
///
/// # Errors
/// As [`BuildFactory::with_providers`], if two of the defaults share a
/// name, which the tests pin they do not.
pub fn default_llama_factory() -> BunsenResult<BuildFactory<LlamaConstructConfig>> {
    BuildFactory::new().with_providers(default_llama_providers())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::{
        data::{
            builds::CONFIG,
            pretrained::Prefabs,
        },
        kits::{
            language::generation::llama::{
                LlamaContractConfig,
                interop::transformers::llama_config_from_str,
            },
            support::construct::{
                GENERATION_CONFIG,
                TOKENIZER,
                TOKENIZER_CONFIG,
            },
        },
        support::testing::{
            config_eq,
            testdata,
        },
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
    /// is pinned to one URL; the default model is the smallest chat row.
    #[test]
    fn test_rows_are_pinned() {
        let factory = default_llama_factory().unwrap();
        crate::kits::support::pretrained::testing::assert_catalog_then_hf(&factory);
        assert_eq!(
            factory.ids(),
            NAMES
                .iter()
                .map(|n| format!("catalog:meta/llama/{n}"))
                .collect::<Vec<_>>()
        );
        crate::kits::support::pretrained::testing::assert_rows_pinned(
            &factory,
            &[CONFIG, TOKENIZER, TOKENIZER_CONFIG, GENERATION_CONFIG],
            None,
        );
        for name in NAMES {
            let (_, row) = factory.lookup(name).unwrap();
            assert_eq!(row.name, format!("meta/llama/{name}"));
        }
        assert_eq!(
            factory.lookup(DEFAULT_LLAMA_MODEL).unwrap().1.name,
            "meta/llama/llama-3.2-1b-instruct"
        );
    }

    /// Each row's `config.json`, committed under `testdata/llama/` at the
    /// row's digest, is the geometry of a prefab.
    #[test]
    fn test_rows_match_their_prefabs() {
        let factory = default_llama_factory().unwrap();
        for name in NAMES {
            let (_, row) = factory.lookup(name).unwrap();
            let map = &row.resource_set();

            let path = testdata!(format!("llama/{name}.config.json"));
            assert_eq!(
                Some(crate::data::cache::sha256_of(std::path::Path::new(&path)).unwrap()),
                map.get(CONFIG).unwrap().sha256,
                "{name}: the committed config.json is the pinned one"
            );
            let config = llama_config_from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            assert!(
                LlamaContractConfig::PREFABS
                    .iter()
                    .any(|(_, prefab)| config_eq(&prefab(), &config)),
                "{name}: its config.json is no prefab's geometry"
            );
        }
    }

    /// `contract.yml` loads as a base catalog's contracts, and its slots are
    /// the resource keys the loader reads, of the kinds it reads them as.
    #[test]
    fn test_the_contract_is_the_loaders() {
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
                pretrained::catalog_contracts::testing::contract_lines,
            },
        };
        assert_eq!(
            contract_lines(LLAMA_CONTRACT),
            [
                format!("llama-lm: {CHECKPOINT} [{SAFETENSORS}, {SAFETENSORS_INDEX}]"),
                format!("llama-lm: {CONFIG} [{JSON}]"),
                format!("llama-lm: {GENERATION_CONFIG} [{GENERATION_CONFIG_JSON}]"),
                format!("llama-lm: {TOKENIZER} [{TOKENIZER_JSON}]"),
                format!("llama-lm: {TOKENIZER_CONFIG} [{TOKENIZER_CONFIG_JSON}]"),
            ]
        );
    }
}
