//! # Constructing a Llama pretrained
use super::{
    CHECKPOINT,
    DEFAULT_LLAMA_MODEL,
    LLAMA_CATALOG_CONTRACT,
    LLAMA_KIT,
};
use crate::{
    blocks::transformers::models::language_decoder::LmDecoderModel,
    burner::module::Rekey,
    errors::BunsenResult,
    kits::{
        language::generation::{
            attention_lm::AttentionLmContractConfig,
            llama::interop::transformers::llama_config,
        },
        support::{
            construct::LmConstruct,
            pretrained::TransformersLmDecoderKit,
            transformers::interop::{
                TransformersConfigJson,
                causal_lm_rekey,
                llama_layer_rekey,
            },
        },
    },
};

/// How a Llama pretrained is built: its safetensors checkpoint (one file or
/// shards) read into the geometry its `config.json` gives
/// ([`llama_config`]), in
/// the dtype the load policy resolves; bundled with the positions the
/// `config.json` says it was trained on, and every file of the checkpoint by
/// its key.
///
/// The Llama kit's construct config: its
/// [`ConstructInit`](crate::data::builds::ConstructInit) hook, by the
/// [`TransformersLmKit`](crate::kits::support::pretrained::TransformersLmKit)
/// it has as a [`TransformersLmDecoderKit`].
/// [`default_llama_factory`](super::default_llama_factory) attaches it; a
/// caller never builds one.
#[derive(Clone, Debug, Default)]
pub struct LlamaConstructConfig;

impl TransformersLmDecoderKit for LlamaConstructConfig {
    type Config = AttentionLmContractConfig;

    const CATALOG_CONTRACT: &'static str = LLAMA_CATALOG_CONTRACT;
    const CHECKPOINT: &'static str = CHECKPOINT;
    const DEFAULT_MODEL: &'static str = DEFAULT_LLAMA_MODEL;
    const KIT: &'static str = LLAMA_KIT;
    const NAME: &'static str = "Llama";

    fn config(c: &TransformersConfigJson) -> BunsenResult<AttentionLmContractConfig> {
        llama_config(c)
    }

    /// `transformers`' `LlamaForCausalLM` state-dict names:
    /// [`causal_lm_rekey`] over the Llama line's layers
    /// ([`llama_layer_rekey`]), whose sparse `mlp` mount a dense Llama's names
    /// pass through. Qwen3's and `OLMoE`'s rekeys are the same value.
    fn rekey(
        _config: &AttentionLmContractConfig,
        _model: &LmDecoderModel,
    ) -> Rekey {
        causal_lm_rekey(llama_layer_rekey())
    }
}

pub use crate::kits::support::construct::{
    GENERATION_CONFIG,
    TOKENIZER,
    TOKENIZER_CONFIG,
};

/// A Llama model, the positions it was trained on, and its checkpoint's
/// other files, unread: what a pretrained loads to
/// ([`LmConstruct`]).
///
/// [`default_llama_factory`](super::default_llama_factory)
/// builds one from a name.
pub type LlamaConstruct = LmConstruct<LmDecoderModel>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::builds::ConstructInit,
        errors::{
            BunsenBlame,
            testing::ErrorMatcher,
        },
        kits::support::construct::LmPolicy,
    };

    /// A one-file and a sharded Llama row's resources pick the hook; a
    /// checkpoint of another format (`gguf`) is `Unsupported`.
    #[test]
    fn test_the_hook_follows_the_kind() {
        let row = |name: &str| {
            crate::data::catalog::ProcessCatalog::get()
                .unwrap()
                .build(name)
                .unwrap()
                .resource_set()
        };
        LlamaConstructConfig::for_resource_set(&row("meta/llama-3.2-1b")).unwrap();
        LlamaConstructConfig::for_resource_set(&row("meta/llama-3.1-8b")).unwrap();

        let mut gguf = row("meta/llama-3.2-1b");
        gguf.resources.get_mut(CHECKPOINT).unwrap().format = Some("gguf".to_string());
        ErrorMatcher::unsupported()
            .message_contains("gguf")
            .assert_err(&LlamaConstructConfig::for_resource_set(&gguf));
    }

    /// Every row stops where its `generation_config.json` says, and samples
    /// at its settings (temperature 0.6, top-p 0.9), but Llama Guard 3 8B,
    /// which names none; a chat row's template is its
    /// `tokenizer_config.json`'s, and a pretrained row has none. No row thinks.
    #[test]
    fn test_the_generation_presets() {
        use crate::kits::{
            language::generation::llama::pretrained::default_llama_factory,
            support::model_config::{
                MessageContent,
                SamplingPolicy,
            },
        };

        let factory = default_llama_factory();
        let policy = |spec: &str| factory.resolve_presets(spec, &LmPolicy::default());
        let sampled = Some(SamplingPolicy {
            temperature: 0.6,
            top_k: None,
            top_p: Some(0.9),
            min_p: None,
        });

        for (row, stops, chat) in [
            ("meta/llama-2-7b", &[2][..], false),
            ("meta/llama-2-7b-chat", &[2], true),
            ("meta/llama-3-8b", &[128001], false),
            ("meta/llama-3-8b-instruct", &[128001, 128009], true),
            (
                "meta/llama-3.2-1b-instruct",
                &[128001, 128008, 128009],
                true,
            ),
            ("meta/llama-guard-3-1b", &[128001, 128008, 128009], true),
        ] {
            let r = policy(row).unwrap();
            assert_eq!(r.presets, ["no-thinking"], "{row}");
            let g = &r.config.generation;
            assert_eq!(g.stop_ids, stops, "{row}");
            assert_eq!(g.sampling, sampled, "{row}");
            assert_eq!(g.chat_template.is_some(), chat, "{row}");
            ErrorMatcher::constraint()
                .blame(BunsenBlame::User)
                .message_contains("fixed at `no-thinking`")
                .assert_err(&policy(&format!("{row}[thinking]")));
        }
        let guard = policy("meta/llama-guard-3-8b").unwrap();
        assert_eq!(guard.config.generation.stop_ids, [128001, 128008, 128009]);
        assert_eq!(guard.config.generation.sampling, None);

        // Guard 3 1B's template reads content parts; every other row's, text.
        for id in factory.ids() {
            let parts = id.ends_with("llama-guard-3-1b");
            assert_eq!(
                policy(&id).unwrap().config.generation.message_content,
                if parts {
                    MessageContent::Parts
                } else {
                    MessageContent::Text
                },
                "{id}"
            );
        }
    }
}
