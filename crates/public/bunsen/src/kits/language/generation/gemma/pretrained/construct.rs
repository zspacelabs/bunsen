//! # Constructing a Gemma pretrained
use super::{
    CHECKPOINT,
    DEFAULT_GEMMA_MODEL,
    GEMMA_CATALOG_CONTRACT,
    GEMMA_KIT,
    GEMMA_TEMPLATE_CLASS,
};
use crate::{
    blocks::transformers::models::language_decoder::LmDecoderModel,
    burner::module::Rekey,
    data::catalog::{
        ProcessCatalog,
        presets::ResolvedPresetSet,
    },
    errors::BunsenResult,
    kits::{
        language::generation::gemma::{
            GemmaContractConfig,
            interop::transformers::{
                gemma_config,
                gemma_rekey,
            },
        },
        support::{
            construct::LmConstruct,
            pretrained::{
                ProbeSpec,
                TransformersLmDecoderKit,
            },
            transformers::interop::TransformersConfigJson,
        },
    },
};

/// How a Gemma pretrained is built: its safetensors checkpoint (one file or
/// shards) read into the geometry its `config.json` gives
/// ([`gemma_config`]), in
/// the dtype the load policy resolves; bundled with the positions the
/// `config.json` says it was trained on, and every file of the checkpoint by
/// its key.
///
/// The Gemma kit's construct config: its
/// [`ConstructInit`](crate::data::builds::ConstructInit) hook, by the
/// [`TransformersLmKit`](crate::kits::support::pretrained::TransformersLmKit)
/// it has as a [`TransformersLmDecoderKit`].
/// [`default_gemma_factory`](super::default_gemma_factory) attaches it; a
/// caller never builds one.
#[derive(Clone, Debug, Default)]
pub struct GemmaConstructConfig;

impl TransformersLmDecoderKit for GemmaConstructConfig {
    type Config = GemmaContractConfig;

    const CATALOG_CONTRACT: &'static str = GEMMA_CATALOG_CONTRACT;
    const CHECKPOINT: &'static str = CHECKPOINT;
    const DEFAULT_MODEL: &'static str = DEFAULT_GEMMA_MODEL;
    const KIT: &'static str = GEMMA_KIT;
    const NAME: &'static str = "Gemma";

    fn config(c: &TransformersConfigJson) -> BunsenResult<GemmaContractConfig> {
        gemma_config(c)
    }

    /// [`gemma_rekey`] for `model`'s generation: with post norms (Gemma 2
    /// on) or without (Gemma 1).
    fn rekey(
        _config: &GemmaContractConfig,
        model: &LmDecoderModel,
    ) -> Rekey {
        gemma_rekey(model.decoder.stack.layers[0].attn.post.is_some())
    }

    /// Its `generation_config.json`, when it has one (the stop tokens and
    /// sampling); its `tokenizer_config.json`'s [`END_OF_TURN`] (a turn's
    /// end, which joins the stop tokens) and chat template, when it has one;
    /// and its `chat_template.jinja`, when it has one; probed into the base,
    /// over the [`probe_family`](Self::probe_family). Without a template of
    /// its own, it renders with the family's.
    fn probes() -> Vec<ProbeSpec> {
        vec![
            ProbeSpec::into_base("generation_config", GENERATION_CONFIG),
            ProbeSpec::into_base("tokenizer_config", TOKENIZER_CONFIG).with_token(END_OF_TURN),
            ProbeSpec::into_base("chat_template", TOKENIZER_CONFIG),
            ProbeSpec::into_base("chat_template", CHAT_TEMPLATE),
        ]
    }

    /// The [`GEMMA_TEMPLATE_CLASS`]'s presets.
    fn probe_family() -> BunsenResult<ResolvedPresetSet> {
        ProcessCatalog::get()?.template_presets(GEMMA_TEMPLATE_CLASS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::builds::ConstructInit,
        errors::testing::ErrorMatcher,
        kits::{
            language::generation::gemma::pretrained::default_gemma_factory,
            support::construct::LmPolicy,
        },
    };

    /// A Gemma 3 and a Gemma 2 row's resources pick the hook; a checkpoint of
    /// another format (`gguf`) is `Unsupported`.
    #[test]
    fn test_the_hook_follows_the_kind() {
        GemmaConstructConfig::for_resource_set(
            &crate::data::catalog::ProcessCatalog::get()
                .unwrap()
                .build("gemma/gemma-3-270m")
                .unwrap()
                .resource_set(),
        )
        .unwrap();
        GemmaConstructConfig::for_resource_set(
            &crate::data::catalog::ProcessCatalog::get()
                .unwrap()
                .build("gemma/gemma-2-9b-it")
                .unwrap()
                .resource_set(),
        )
        .unwrap();

        let mut gguf = crate::data::catalog::ProcessCatalog::get()
            .unwrap()
            .build("gemma/gemma-3-270m")
            .unwrap()
            .resource_set();
        gguf.resources.get_mut(CHECKPOINT).unwrap().format = Some("gguf".to_string());
        ErrorMatcher::unsupported()
            .message_contains("gguf")
            .assert_err(&GemmaConstructConfig::for_resource_set(&gguf));
    }

    /// Every row stops where its files say: the end of the text its
    /// `generation_config.json` names, and, for an instruction-tuned row, the
    /// end of a turn its `tokenizer_config.json` gives [`END_OF_TURN`] (106 in
    /// Gemma 3, 107 in Gemma 1 and 2), the two probes' ids joined. A lookup's
    /// patch is an explicit layer over them, which replaces.
    #[test]
    fn test_the_generation_presets() {
        let factory = default_gemma_factory().unwrap();
        let stops = |spec: &str| {
            factory
                .resolve_presets(spec, &LmPolicy::default())
                .unwrap_or_else(|e| panic!("{spec}: {e}"))
                .config
                .generation
                .stop_ids
        };
        assert_eq!(stops("gemma/gemma-3-1b-it"), [1, 106]);
        assert_eq!(stops("gemma/gemma-3-270m"), [1]);
        for row in [
            "gemma/gemma-2-2b-it",
            "gemma/gemma-2-9b-it",
            "gemma/gemma-2b-it",
            "gemma/gemma-7b-it",
        ] {
            assert_eq!(stops(row), [1, 107], "{row}");
        }
        assert_eq!(
            stops("gemma/gemma-2-9b-it{generation: {stop_ids: [1]}}"),
            [1],
            "a lookup's patch replaces the probed stops"
        );
    }

    /// A row's chat template is its own file where it has one (Gemma 3's
    /// `chat_template.jinja`, the rest's `tokenizer_config.json`), and the
    /// [`GEMMA_TEMPLATE_CLASS`]'s own source where it has none (the pretrained
    /// models); a lookup's patch replaces either.
    #[test]
    fn test_the_chat_templates() {
        use crate::kits::support::model_config::ChatTemplateSource;

        let factory = default_gemma_factory().unwrap();
        let template = |spec: &str| {
            factory
                .resolve_presets(spec, &LmPolicy::default())
                .unwrap_or_else(|e| panic!("{spec}: {e}"))
                .config
                .generation
                .chat_template
        };
        let file = |key: &str| {
            Some(ChatTemplateSource::File {
                file: key.to_string(),
            })
        };
        assert_eq!(template("gemma/gemma-3-1b-it"), file("chat_template"));
        assert_eq!(template("gemma/gemma-2-9b-it"), file("tokenizer_config"));
        let family = crate::data::catalog::ProcessCatalog::get()
            .unwrap()
            .template_presets(GEMMA_TEMPLATE_CLASS)
            .unwrap()
            .common["generation"]["chat_template"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(family.contains("<start_of_turn>"));
        for row in ["gemma/gemma-2b", "gemma/gemma-3-270m", "gemma/gemma-2-9b"] {
            assert_eq!(
                template(row),
                Some(ChatTemplateSource::Inline(family.clone())),
                "{row}"
            );
        }
        assert_eq!(
            template("gemma/gemma-3-1b-it{generation: {chat_template: \"{{ messages }}\"}}"),
            Some(ChatTemplateSource::Inline("{{ messages }}".to_string()))
        );
    }
}

pub use crate::kits::support::construct::{
    CHAT_TEMPLATE,
    GENERATION_CONFIG,
    TOKENIZER,
    TOKENIZER_CONFIG,
};

/// A Gemma model, the positions it was trained on, and its checkpoint's
/// other files, unread: what a pretrained loads to ([`LmConstruct`]).
///
/// [`default_gemma_factory`](super::default_gemma_factory)
/// builds one from a name.
pub type GemmaConstruct = LmConstruct<LmDecoderModel>;

/// What ends a turn in a Gemma's chat template, `<end_of_turn>`: a reply
/// stops there as well as at the end of the text. Its id is the
/// tokenizer's (106 in Gemma 3's, 107 in Gemma 1's and 2's), which the
/// `tokenizer_config` probe reads by this name into a row's stop tokens: the
/// `generation_config.json` of some instruction-tuned checkpoints (Gemma 1's,
/// Gemma 2 9B's) names only the end of the text.
pub const END_OF_TURN: &str = "<end_of_turn>";
