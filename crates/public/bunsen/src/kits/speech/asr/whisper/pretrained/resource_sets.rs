//! # Whisper resource sets

/// The key of the checkpoint in a Whisper resource set.
pub use crate::data::builds::CHECKPOINT;
use crate::{
    data::resources::ResourceSet,
    kits::speech::asr::whisper::driver::WhisperSpecialIds,
};

/// The key of the `.tiktoken` vocabulary in a Whisper resource set.
pub const VOCABULARY: &str = "vocabulary";

/// The label on the vocabularies.
pub const TIKTOKEN: &str = "tiktoken";

/// Which of the two rank files a checkpoint decodes through:
/// `multilingual.tiktoken` for a multilingual layout, `gpt2.tiktoken` for
/// an English-only one.
///
/// [`for_layout`](Self::for_layout) is the rule a path model's vocabulary
/// is derived by, and a named row's is checked against;
/// [`resource_set`](Self::resource_set) is the file, as a resource
/// set. The two files number their tokens differently, and a checkpoint
/// decoded through the wrong one produces text that is wrong without being
/// obviously so, so the rule takes the token layout, which comes from the
/// checkpoint's vocabulary size, and the pairing stays out of the caller's
/// hands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhisperVocabulary {
    /// `multilingual.tiktoken`: every multilingual checkpoint's.
    Multilingual,

    /// `gpt2.tiktoken`: the English-only (`*.en`) checkpoints'.
    Gpt2,
}

impl WhisperVocabulary {
    /// Both, multilingual first.
    pub const ALL: [Self; 2] = [Self::Multilingual, Self::Gpt2];

    /// The vocabulary a token layout selects.
    pub fn for_layout(ids: &WhisperSpecialIds) -> Self {
        if ids.is_multilingual() {
            Self::Multilingual
        } else {
            Self::Gpt2
        }
    }

    /// The rank file's full name in the built-in catalog:
    /// `openai/whisper/multilingual.tiktoken` or
    /// `openai/whisper/gpt2.tiktoken`.
    pub fn resource_name(self) -> &'static str {
        match self {
            Self::Multilingual => "openai/whisper/multilingual.tiktoken",
            Self::Gpt2 => "openai/whisper/gpt2.tiktoken",
        }
    }

    /// The rank file, as a resource set, pinned to
    /// [`OPENAI_VOCAB_REVISION`](super::OPENAI_VOCAB_REVISION).
    /// `multilingual.tiktoken`'s last line is `= 50256`, base64 of nothing,
    /// and that empty token is real; bunsen's parser reads it as such.
    ///
    /// # Panics
    /// When the built-in catalog lacks it, a bug in the catalog.
    pub fn resource_set(self) -> ResourceSet {
        crate::data::catalog::ProcessCatalog::get()
            .and_then(|c| c.resource(self.resource_name(), VOCABULARY))
            .unwrap_or_else(|e| panic!("the Whisper vocabulary {}: {e}", self.resource_name()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::{
            catalog::build_geometry,
            resources::{
                PYTORCH,
                Source,
                resolve_dir_template,
            },
        },
        kits::speech::asr::whisper::{
            WhisperGeometry,
            pretrained::{
                OPENAI_LOCAL_DIR,
                WHISPER_CATALOG_CONTRACT,
            },
        },
    };

    /// The token layout of the built-in catalog's Whisper build `name`.
    fn ids_of(name: &str) -> WhisperSpecialIds {
        let geometry: WhisperGeometry = build_geometry(name).unwrap();
        let cfg = geometry.to_api_config();
        *cfg.token_layout
            .policy_for_vocab(cfg.vocab_size)
            .unwrap()
            .ids()
    }

    /// Every catalog row's checkpoint is one pinned resource, labeled
    /// `checkpoint` under the `openai` namespace, found under upstream's root
    /// before upstream's URL, and that URL is addressed by the digest that
    /// pins it; upstream's root is `$XDG_CACHE_HOME/whisper`, else
    /// `~/.cache/whisper`.
    #[test]
    fn test_checkpoints_validate_and_pin_their_urls() {
        let provider =
            crate::data::catalog::ProcessCatalog::expect_provider(WHISPER_CATALOG_CONTRACT);
        // The rows of `bunsen-catalog/catalog/whisper.yml`: four sizes, each
        // multilingual and `.en`, `large-v1` to `large-v3`, and
        // `large-v3-turbo`.
        assert_eq!(provider.builds().len(), 12);
        let upstream_root = resolve_dir_template("$XDG_CACHE_HOME/whisper")
            .or_else(|| resolve_dir_template("~/.cache/whisper"));

        for row in provider.builds() {
            let name = &row.name;
            row.resource_set().validate().unwrap();
            let set_r = row.resource_set();
            let r = set_r.get(CHECKPOINT).unwrap();
            assert!(r.name.starts_with("openai/whisper/"), "{name}: {}", r.name);
            assert_eq!(r.format.as_deref(), Some(PYTORCH), "{name}");
            let sha256 = r.sha256.as_deref().expect("every checkpoint is pinned");
            assert_eq!(r.file, format!("{}.pt", name.leaf()), "{name}");
            assert_eq!(r.sources.len(), 2, "{name}");
            let Source::LocalDir {
                name: dir_name,
                dir,
            } = &r.sources[0]
            else {
                panic!("{name}: upstream's root comes first");
            };
            assert_eq!(dir_name, OPENAI_LOCAL_DIR, "{name}");
            assert_eq!(dir, &upstream_root, "{name}");
            assert_eq!(
                r.urls(),
                vec![format!(
                    "https://openaipublic.azureedge.net/main/whisper/models/{sha256}/{}",
                    r.file
                )],
                "{name}"
            );
        }
        assert!(
            resolve_dir_template("~/.cache/whisper").is_some_and(|d| d.ends_with(".cache/whisper"))
        );
    }

    /// The vocabulary resource sets validate, each one `tiktoken` resource
    /// named after its file and pinned to the commit.
    #[test]
    fn test_vocabulary_bundles() {
        for vocabulary in WhisperVocabulary::ALL {
            let owned = vocabulary.resource_set();
            owned.validate().unwrap();
            assert_eq!(owned.keys(), [VOCABULARY], "{}", owned.name);
            let r = owned.get(VOCABULARY).unwrap();
            assert_eq!(r.name, vocabulary.resource_name());
            assert_eq!(r.format.as_deref(), Some(TIKTOKEN));
            assert!(r.is_pinned());
            assert_eq!(owned.name, vocabulary.resource_name());
            assert_eq!(owned.name, format!("openai/whisper/{}", r.file));
            let urls = r.urls();
            assert_eq!(urls.len(), 1);
            assert!(
                urls[0].contains("839639a223b92ad61851baae9ad8a695ccb41ce5"),
                "{}",
                urls[0]
            );
            assert!(urls[0].ends_with(&format!("/{}", r.file)), "{}", urls[0]);
        }
    }

    /// The layout picks the vocabulary: GPT-2's for `.en`, the multilingual
    /// one otherwise.
    #[test]
    fn test_vocabulary_rule() {
        let rule = |name: &str| WhisperVocabulary::for_layout(&ids_of(name));
        assert_eq!(rule("openai/whisper/tiny"), WhisperVocabulary::Multilingual);
        assert_eq!(rule("openai/whisper/tiny.en"), WhisperVocabulary::Gpt2);
        assert_eq!(
            rule("openai/whisper/large/large-v3"),
            WhisperVocabulary::Multilingual
        );
        assert_eq!(
            rule("openai/whisper/tiny").resource_name(),
            "openai/whisper/multilingual.tiktoken"
        );
        assert_eq!(
            rule("openai/whisper/tiny.en").resource_name(),
            "openai/whisper/gpt2.tiktoken"
        );
    }
}
