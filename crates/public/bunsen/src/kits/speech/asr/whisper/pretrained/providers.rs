//! # Whisper pretrained providers

use alloc::sync::Arc;

use crate::data::builds::{
    BuildProvider,
    HfProvider,
};

/// The Whisper kit's name: its rows' `kit` tag.
pub const WHISPER_KIT: &str = "whisper";

/// The name of the local-dir base that is `openai-whisper`'s download
/// root; a [`ResourceCacheOptions`](crate::data::resources::ResourceCacheOptions)
/// override by this name points it elsewhere.
pub const OPENAI_LOCAL_DIR: &str = "openai-whisper";

/// What the whisper kit's loader implements, as a build catalog's contract:
/// `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const WHISPER_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's loader implements, by its name in the built-in
/// catalog's `$contracts`: the kit's `catalog:` rows are its builds.
pub const WHISPER_CATALOG_CONTRACT: &str = "whisper-asr";

/// Whisper's compiled-in providers, in search order: the catalog provider,
/// then Hugging Face, which answers only `hf:org/repo`, through the cache,
/// and lists nothing.
///
/// The data layer's [`HfProvider`] serves the last: a repo's
/// `transformers` safetensors checkpoint, one file or shards, under
/// [`CHECKPOINT`](crate::kits::speech::asr::whisper::pretrained::CHECKPOINT). The factory over these is
/// [`default_whisper_factory`](super::default_whisper_factory).
pub fn default_whisper_providers() -> Vec<Arc<dyn BuildProvider>> {
    vec![
        Arc::new(crate::data::catalog::ProcessCatalog::expect_provider(
            WHISPER_CATALOG_CONTRACT,
        )),
        Arc::new(HfProvider::new()),
    ]
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::kits::speech::asr::whisper::{
        WhisperGeometry,
        driver::WhisperSpecialIds,
        pretrained::{
            CHECKPOINT,
            VOCABULARY,
            WhisperVocabulary,
        },
    };

    fn well_known() -> crate::data::builds::CatalogBuildProvider {
        crate::data::catalog::ProcessCatalog::expect_provider(WHISPER_CATALOG_CONTRACT)
    }

    fn leaf(name: &crate::data::catalog::CatalogName) -> &str {
        name.leaf()
    }

    /// The geometry the row states.
    fn geometry_of(row: &crate::data::catalog::ResolvedBuild) -> WhisperGeometry {
        serde_json::from_value(
            row.args
                .get(crate::data::builds::GEOMETRY)
                .unwrap_or_else(|| panic!("{}: no stated geometry", row.name))
                .value
                .clone(),
        )
        .unwrap_or_else(|e| panic!("{}: {e}", row.name))
    }

    /// The token layout a geometry's vocabulary size implies.
    fn layout_of(geometry: &WhisperGeometry) -> WhisperSpecialIds {
        let cfg = geometry.to_api_config();
        *cfg.token_layout
            .policy_for_vocab(cfg.vocab_size)
            .unwrap()
            .ids()
    }

    /// Every row states a geometry `openai-whisper`'s `ModelDimensions`
    /// can be: it survives `to_api_config` and back, divides into whole
    /// heads, has the 3000 audio and 448 text contexts, and a vocabulary of
    /// its variant (51864 for `.en`, which has no language block; 51866 for
    /// `large-v3` and `large-v3-turbo`, which add `yue`; 51865 otherwise).
    /// Each fuses into a checkpoint and a vocabulary, the checkpoint file
    /// named after the row and pinned.
    #[test]
    fn test_every_row_states_its_geometry_and_fuses() {
        let provider = well_known();
        for row in provider.builds() {
            let name = leaf(&row.name);
            let geometry = geometry_of(row);
            assert_eq!(geometry.to_api_config().geometry(), geometry, "{name}");
            assert_eq!(geometry.d_model % geometry.d_head, 0, "{name}");
            assert_eq!(geometry.max_audio_ctx, 3000, "{name}");
            assert_eq!(geometry.max_text_ctx, 448, "{name}");
            let vocab = if name.ends_with(".en") {
                51864
            } else if name.starts_with("large-v3") {
                51866
            } else {
                51865
            };
            assert_eq!(geometry.vocab_size, vocab, "{name}");
            let map = &row.resource_set();
            map.validate().unwrap();
            assert_eq!(map.keys(), [CHECKPOINT, VOCABULARY], "{}", row.name);
            let checkpoint = map.get(CHECKPOINT).unwrap();
            assert_eq!(checkpoint.file, format!("{name}.pt"));
            assert!(checkpoint.is_pinned());
            assert!(map.get(VOCABULARY).unwrap().is_pinned());
        }
        assert_eq!(provider.builds().len(), 12);
    }

    /// The vocabulary a row declares is the one the rule selects for its
    /// geometry's layout, so a name and a path agree on it.
    #[test]
    fn test_the_declared_vocabulary_is_the_rules() {
        for row in well_known().builds() {
            let set = row.resource_set();
            let declared = set.get(VOCABULARY).unwrap();
            let rule = WhisperVocabulary::for_layout(&layout_of(&geometry_of(row))).resource_set();
            let rule = rule.get(VOCABULARY).unwrap();
            assert_eq!(declared, rule, "{}", row.name);
        }
    }

    /// The catalog provider lists the twelve `openai` rows by full name
    /// and answers shorter spellings, the bare names and upstream's aliases.
    #[test]
    fn test_the_well_known_provider_lists_the_openai_rows() {
        let provider = well_known();
        assert_eq!(provider.name(), "catalog");
        let names: Vec<String> = provider
            .builds()
            .iter()
            .map(|r| r.name.to_string())
            .collect();
        assert_eq!(names.len(), 12);
        assert!(
            names.iter().all(|n| n.starts_with("openai/whisper/")),
            "{names:?}"
        );
        let name = |spec: &str| provider.lookup(spec).unwrap().map(|p| p.name.to_string());
        assert_eq!(
            name("openai/tiny.en").as_deref(),
            Some("openai/whisper/tiny.en")
        );
        assert_eq!(
            name("openai/turbo").as_deref(),
            Some("openai/whisper/large/large-v3-turbo")
        );
        assert_eq!(
            name("turbo").as_deref(),
            Some("openai/whisper/large/large-v3-turbo")
        );
        assert_eq!(
            name("large").as_deref(),
            Some("openai/whisper/large/large-v3")
        );
        assert_eq!(
            name("large-v3-turbo").as_deref(),
            Some("openai/whisper/large/large-v3-turbo")
        );
        assert_eq!(name("openai/gigantic"), None);
        assert_eq!(name("gigantic"), None);
    }

    /// No two rows share a leaf name or an alias.
    #[test]
    fn test_names_and_aliases_are_unique() {
        let provider = well_known();
        let mut names: Vec<&str> = provider
            .builds()
            .iter()
            .flat_map(|p| core::iter::once(leaf(&p.name)).chain(p.aliases.iter().map(leaf)))
            .collect();
        let n = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), n, "a name is repeated");
    }

    /// `contract.yml` loads as a base catalog's contracts, and its slots are
    /// the resource keys the loader reads, of the kinds it reads them as, and
    /// the geometry it checks a checkpoint against.
    #[test]
    fn test_the_contract_is_the_loaders() {
        use crate::{
            data::resources::PYTORCH,
            kits::{
                speech::asr::whisper::pretrained::TIKTOKEN,
                support::pretrained::catalog_contracts::testing::contract_lines,
            },
        };
        assert_eq!(
            contract_lines(WHISPER_CONTRACT),
            [
                format!("whisper-asr: {CHECKPOINT} [{PYTORCH}]"),
                format!("whisper-asr: {VOCABULARY} [{TIKTOKEN}]"),
                "whisper-asr: geometry: \"geometry\"".to_string(),
            ]
        );
    }
}
