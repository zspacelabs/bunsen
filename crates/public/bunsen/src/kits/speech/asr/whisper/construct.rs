//! # The Whisper construct, and the policy its presets resolve to

use alloc::{
    fmt,
    sync::Arc,
};

use serde::{
    Deserialize,
    Serialize,
};

use crate::{
    data::catalog::presets::PresetSelection,
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
    kits::{
        speech::asr::whisper::{
            Whisper,
            WhisperMeta,
            blocks::{
                WhisperAudioEncoderMeta,
                WhisperTextDecoderMeta,
            },
            driver::{
                WhisperTask,
                WhisperTokenLayout,
            },
        },
        support::{
            decoding::LogitFilter,
            tokens::TiktokenRanks,
        },
    },
};

/// A loaded Whisper model with its token layout and, when it has one, its
/// vocabulary.
///
/// What a Whisper pretrained builds
/// ([`WhisperConstructConfig`](crate::kits::speech::asr::whisper::pretrained::WhisperConstructConfig)'s
/// `Built`, through `load_construct` on the factory), and what the driver
/// holds behind an `Arc`: the model, its token layout, and, when the
/// pretrained has one, the base vocabulary a decode needs for text and for
/// upstream's default suppress list.
/// [`WhisperEngineConfig::try_init`](super::driver::WhisperEngineConfig::try_init)
/// builds an engine over one; several engines over one loaded model share
/// the `Arc`.
///
/// A construct without a vocabulary is ids only, which is still a complete
/// result: the layout needs no file, and a driver over it emits ids and
/// applies no suppress list.
#[derive(Debug)]
pub struct WhisperConstruct {
    /// The model.
    pub model: Whisper,

    /// The token layout the model's vocabulary follows.
    pub layout: WhisperTokenLayout,

    /// The base vocabulary, when the construct has one. `None` is ids only: no
    /// text, and no default suppress list.
    pub ranks: Option<TiktokenRanks>,

    /// How it decodes: what its presets resolved to; the default until
    /// [`with_policy`](Self::with_policy). A driver takes it with
    /// [`WhisperEngineConfig::with_policy`](super::driver::WhisperEngineConfig::with_policy).
    pub policy: WhisperPolicy,

    /// The presets applied, and the lookup's patch.
    pub presets: PresetSelection,
}

impl WhisperConstruct {
    /// A construct over a model with an explicit token layout, and no
    /// vocabulary.
    pub fn new(
        model: Whisper,
        layout: WhisperTokenLayout,
    ) -> Self {
        Self {
            model,
            layout,
            ranks: None,
            policy: WhisperPolicy::default(),
            presets: PresetSelection::default(),
        }
    }

    /// Sets the decode policy, and the presets that resolved it.
    pub fn with_policy(
        mut self,
        policy: WhisperPolicy,
        presets: PresetSelection,
    ) -> Self {
        self.policy = policy;
        self.presets = presets;
        self
    }

    /// A construct over a model, deriving the token layout from the model's
    /// vocabulary size, and no vocabulary.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, if the vocabulary size is not a Whisper
    /// layout. A caller that loaded the model from a checkpoint passes the
    /// blame on.
    pub fn from_model(model: Whisper) -> BunsenResult<Self> {
        let layout = model.token_layout().policy_for_vocab(model.vocab_size())?;
        Ok(Self::new(model, layout))
    }

    /// Attaches the base vocabulary.
    pub fn with_ranks(
        mut self,
        ranks: TiktokenRanks,
    ) -> Self {
        self.ranks = Some(ranks);
        self
    }

    /// Checks the parts agree: every id of the layout is inside the
    /// model's vocabulary, and the vocabulary, if there is one, has the
    /// layout's base ranks.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause naming the disagreement. A caller that
    /// loaded the parts from a checkpoint passes the blame on.
    pub fn try_validate(&self) -> BunsenResult<()> {
        let ids = self.layout.ids();
        if ids.n_vocab() > self.model.vocab_size() {
            return Err(ConstraintError::new(
                "WhisperConstruct",
                "",
                Rule::Relation {
                    lhs: ("layout.ids().n_vocab()".into(), ids.n_vocab().to_string()),
                    op: "<=",
                    rhs: (
                        "model.vocab_size()".into(),
                        self.model.vocab_size().to_string(),
                    ),
                },
            )
            .into());
        }
        if let Some(ranks) = &self.ranks {
            self.layout.token_spans(ranks)?;
        }
        Ok(())
    }

    /// Upstream's default logit filters over the vocabulary: the blank and
    /// the non-speech suppress list. None without a vocabulary.
    pub fn default_filters(&self) -> Vec<Arc<dyn LogitFilter>> {
        match &self.ranks {
            Some(ranks) => self.layout.ids().default_filters(ranks),
            None => Vec::new(),
        }
    }

    /// A detokenizer over the vocabulary, if there is one.
    ///
    /// # Errors
    /// As [`WhisperTokenLayout::detokenizer`].
    #[cfg(feature = "tokenizer")]
    pub fn detokenizer(
        &self
    ) -> BunsenResult<Option<crate::kits::support::tokens::WordchipperDetokenizer<u16>>> {
        self.ranks
            .as_ref()
            .map(|ranks| self.layout.detokenizer(ranks))
            .transpose()
    }
}

impl fmt::Display for WhisperConstruct {
    /// One line of what was loaded: `80 mels, vocabulary 51865, d_model
    /// 512, 6 + 6 layers, 50257 ranks`, or `ids only` in place of the
    /// ranks for a construct without a vocabulary.
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(
            f,
            "{} mels, vocabulary {}, d_model {}, {} + {} layers",
            self.model.n_mels(),
            self.model.vocab_size(),
            self.model.d_model(),
            self.model.encoder().n_layers(),
            self.model.decoder().n_layers(),
        )?;
        match &self.ranks {
            Some(ranks) => write!(f, ", {} ranks", ranks.len()),
            None => f.write_str(", ids only"),
        }
    }
}

/// How a Whisper pretrained decodes: what its presets, and a lookup's patch,
/// set; a [`WhisperConstruct`] carries the one they
/// resolved to, and
/// [`WhisperEngineConfig::with_policy`](super::driver::WhisperEngineConfig::with_policy)
/// applies it to a driver.
///
/// The multilingual rows have a `task` axis (`[transcribe]`, the default,
/// and `[translate]`); every other field is set by a patch:
/// `'openai/small[translate]{beam_size: 1}'`.
///
/// The defaults are `openai-whisper`'s `transcribe` command's: a beam of 5,
/// up to 224 tokens a window, each window prompted with the transcript so
/// far, and upstream's temperature ladder when a window's decode fails its
/// thresholds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WhisperPolicy {
    /// Transcribe, or translate to English.
    pub task: WhisperTask,

    /// A Whisper language code (`en`, `de`, ...); detected from the first
    /// window when `None`.
    pub language: Option<String>,

    /// Emit timestamp tokens and split segments on them.
    pub timestamps: bool,

    /// Beams in the search; 1 is greedy.
    pub beam_size: usize,

    /// The most tokens a window generates.
    pub max_tokens: usize,

    /// Prompt each window with the transcript so far.
    pub condition_on_previous_text: bool,

    /// Climb upstream's temperature ladder when a window's decode fails its
    /// thresholds; temperature zero alone otherwise.
    pub fallback: bool,
}

impl Default for WhisperPolicy {
    fn default() -> Self {
        Self {
            task: WhisperTask::Transcribe,
            language: None,
            timestamps: false,
            beam_size: 5,
            max_tokens: 224,
            condition_on_previous_text: true,
            fallback: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::{
        burner::module::ModuleInit,
        errors::testing::ErrorMatcher,
        kits::speech::asr::whisper::{
            WhisperGeometry,
            blocks::WhisperTokenLayoutConfig,
        },
        support::testing::cpu_device,
    };

    /// A model with a 64-id vocabulary, which is not a Whisper layout.
    fn tiny_model() -> Whisper {
        WhisperGeometry::openai(8, 64, 64, 1, 1)
            .to_api_config()
            .try_init(&cpu_device())
            .unwrap()
    }

    /// A layout that fits 64 ids: two base ranks, one language, one
    /// timestamp.
    fn tiny_layout() -> WhisperTokenLayout {
        WhisperTokenLayoutConfig::new()
            .with_languages(vec!["en".to_string()])
            .with_timestamp_tokens(1)
            .policy(2, 1)
            .unwrap()
    }

    /// Without a vocabulary the construct is ids only: no filters, no text.
    #[test]
    #[serial]
    fn test_ids_only() {
        let construct = WhisperConstruct::new(tiny_model(), tiny_layout());
        let shown = construct.to_string();
        assert!(shown.contains(" mels, vocabulary "), "{shown}");
        assert!(shown.ends_with(" layers, ids only"), "{shown}");
        construct.try_validate().unwrap();
        assert!(construct.ranks.is_none());
        assert!(construct.default_filters().is_empty());
        #[cfg(feature = "tokenizer")]
        assert!(construct.detokenizer().unwrap().is_none());
    }

    /// A vocabulary with the layout's base ranks gives filters and text; one
    /// with another count is refused.
    #[test]
    #[serial]
    fn test_with_a_vocabulary() {
        let ranks = TiktokenRanks::parse("IA== 0\nb2s= 1\n").unwrap();
        let construct = WhisperConstruct::new(tiny_model(), tiny_layout()).with_ranks(ranks);
        assert!(construct.to_string().ends_with(" ranks"), "{construct}");
        construct.try_validate().unwrap();
        assert!(!construct.default_filters().is_empty());
        #[cfg(feature = "tokenizer")]
        {
            use crate::kits::support::tokens::Detokenizer;
            assert_eq!(
                construct
                    .detokenizer()
                    .unwrap()
                    .unwrap()
                    .detokenize(&[1])
                    .unwrap(),
                "ok"
            );
        }

        let short = WhisperConstruct::new(tiny_model(), tiny_layout())
            .with_ranks(TiktokenRanks::parse("IA== 0\n").unwrap());
        ErrorMatcher::constraint()
            .has_cause::<ConstraintError>()
            .assert_err(&short.try_validate());
    }

    /// A layout with more ids than the model has is refused, and a model
    /// whose vocabulary is not a Whisper size cannot derive one.
    #[test]
    #[serial]
    fn test_layout_must_fit_the_model() {
        let too_big = WhisperConstruct::new(
            tiny_model(),
            WhisperTokenLayout::from_vocab_size(51865).unwrap(),
        );
        ErrorMatcher::constraint()
            .has_cause::<ConstraintError>()
            .message_contains("51865")
            .assert_err(&too_big.try_validate());
        ErrorMatcher::constraint()
            .has_cause::<ConstraintError>()
            .assert_err(&WhisperConstruct::from_model(tiny_model()));
    }
}
