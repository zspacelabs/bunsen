//! # Constructing an attention language model pretrained
use super::{
    ATTENTION_LM_KIT,
    CHECKPOINT,
    DEFAULT_LLAMA_MODEL,
    DEFAULT_OLMOE_MODEL,
    DEFAULT_QWEN3_MODEL,
    LLAMA_CATALOG_CONTRACT,
    OLMOE_CATALOG_CONTRACT,
    QWEN3_CATALOG_CONTRACT,
};
use crate::{
    blocks::transformers::models::language_decoder::LmDecoderModel,
    burner::module::Rekey,
    errors::BunsenResult,
    kits::{
        language::generation::attention_lm::{
            AttentionLmContractConfig,
            interop::transformers::{
                llama_config,
                olmoe_config,
                qwen3_config,
            },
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
/// The attention LM kit's Llama construct config: its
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
    const KIT: &'static str = ATTENTION_LM_KIT;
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

/// How a Qwen3 pretrained is built: its safetensors checkpoint (one file or
/// shards) read into the geometry its `config.json` gives
/// ([`qwen3_config`]), in
/// the dtype the load policy resolves; bundled with the positions the
/// `config.json` says it was trained on, and every file of the checkpoint by
/// its key.
///
/// The attention LM kit's Qwen3 construct config: its
/// [`ConstructInit`](crate::data::builds::ConstructInit) hook, by the
/// [`TransformersLmKit`](crate::kits::support::pretrained::TransformersLmKit)
/// it has as a [`TransformersLmDecoderKit`].
/// [`default_qwen3_factory`](super::default_qwen3_factory) attaches it; a
/// caller never builds one.
#[derive(Clone, Debug, Default)]
pub struct Qwen3ConstructConfig;

impl TransformersLmDecoderKit for Qwen3ConstructConfig {
    type Config = AttentionLmContractConfig;

    const CATALOG_CONTRACT: &'static str = QWEN3_CATALOG_CONTRACT;
    const CHECKPOINT: &'static str = CHECKPOINT;
    const DEFAULT_MODEL: &'static str = DEFAULT_QWEN3_MODEL;
    const KIT: &'static str = ATTENTION_LM_KIT;
    const NAME: &'static str = "Qwen3";

    fn config(c: &TransformersConfigJson) -> BunsenResult<AttentionLmContractConfig> {
        qwen3_config(c, false)
    }

    /// `transformers`' `Qwen3ForCausalLM` and `Qwen3MoeForCausalLM`
    /// state-dict names: [`causal_lm_rekey`] over the Llama line's layers
    /// ([`llama_layer_rekey`]: the attention's QK-norms, and a Qwen3-MoE's
    /// sparse `mlp`). Llama's and `OLMoE`'s rekeys are the same value.
    ///
    /// A tied model's `lm_head.weight` (`Qwen3-0.6B` carries a copy of the
    /// embedding there) is unused, as `transformers` ties over it.
    fn rekey(
        _config: &AttentionLmContractConfig,
        _model: &LmDecoderModel,
    ) -> Rekey {
        causal_lm_rekey(llama_layer_rekey())
    }
}

/// How an `OLMoE` pretrained is built: its safetensors checkpoint (one file
/// or shards) read into the geometry its `config.json` gives
/// ([`olmoe_config`]), its experts stacked, in the dtype the load policy
/// resolves; bundled with the positions the `config.json` says it was
/// trained on, and every file of the checkpoint by its key.
///
/// The attention LM kit's `OLMoE` construct config: its
/// [`ConstructInit`](crate::data::builds::ConstructInit) hook, by the
/// [`TransformersLmKit`](crate::kits::support::pretrained::TransformersLmKit)
/// it has as a [`TransformersLmDecoderKit`].
/// [`default_olmoe_factory`](super::default_olmoe_factory) attaches it; a
/// caller never builds one.
#[derive(Clone, Debug, Default)]
pub struct OlmoeConstructConfig;

impl TransformersLmDecoderKit for OlmoeConstructConfig {
    type Config = AttentionLmContractConfig;

    const CATALOG_CONTRACT: &'static str = OLMOE_CATALOG_CONTRACT;
    const CHECKPOINT: &'static str = CHECKPOINT;
    const DEFAULT_MODEL: &'static str = DEFAULT_OLMOE_MODEL;
    const KIT: &'static str = ATTENTION_LM_KIT;
    const NAME: &'static str = "OLMoE";

    fn config(c: &TransformersConfigJson) -> BunsenResult<AttentionLmContractConfig> {
        olmoe_config(c)
    }

    /// `transformers`' `OlmoeForCausalLM` state-dict names:
    /// [`causal_lm_rekey`] over the Llama line's layers
    /// ([`llama_layer_rekey`]: pre-norm, the attention's `{q,k}_norm` its
    /// QK-norms, each a projection's width; the sparse `mlp`, its experts
    /// stored one tensor per expert and stacked at load). Llama's and Qwen3's
    /// rekeys are the same value.
    ///
    /// A tied model's `lm_head.weight` is unused, as `transformers` ties over
    /// it under `tie_word_embeddings`.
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

/// An attention language model, the positions it was trained on, and its
/// checkpoint's other files, unread: what a pretrained of any of the kit's
/// layouts loads to ([`LmConstruct`]).
///
/// [`default_llama_factory`](super::default_llama_factory),
/// [`default_qwen3_factory`](super::default_qwen3_factory) and
/// [`default_olmoe_factory`](super::default_olmoe_factory) build one from a
/// name.
pub type AttentionLmConstruct = LmConstruct<LmDecoderModel>;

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
    fn test_the_llama_hook_follows_the_kind() {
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
    fn test_the_llama_generation_presets() {
        use crate::kits::{
            language::generation::attention_lm::pretrained::default_llama_factory,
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

    /// A small and a larger Qwen3 row's resources pick the hook; a checkpoint
    /// of another format (`gguf`) is `Unsupported`.
    #[test]
    fn test_the_qwen3_hook_follows_the_kind() {
        Qwen3ConstructConfig::for_resource_set(
            &crate::data::catalog::ProcessCatalog::get()
                .unwrap()
                .build("qwen/qwen3-0.6b")
                .unwrap()
                .resource_set(),
        )
        .unwrap();
        Qwen3ConstructConfig::for_resource_set(
            &crate::data::catalog::ProcessCatalog::get()
                .unwrap()
                .build("qwen/qwen3-4b")
                .unwrap()
                .resource_set(),
        )
        .unwrap();

        let mut gguf = crate::data::catalog::ProcessCatalog::get()
            .unwrap()
            .build("qwen/qwen3-0.6b")
            .unwrap()
            .resource_set();
        gguf.resources.get_mut(CHECKPOINT).unwrap().format = Some("gguf".to_string());
        ErrorMatcher::unsupported()
            .message_contains("gguf")
            .assert_err(&Qwen3ConstructConfig::for_resource_set(&gguf));
    }

    /// The hybrid chat rows think by default and answer at once by name,
    /// each under its card's sampling; every row stops where its
    /// `generation_config.json` says; the pretrained models and the
    /// fixed-mode 2507 builds have no `thinking-mode` axis.
    #[test]
    fn test_the_qwen3_generation_presets() {
        use crate::kits::{
            language::generation::attention_lm::pretrained::default_qwen3_factory,
            support::model_config::SamplingPolicy,
        };

        let factory = default_qwen3_factory();
        let policy = |spec: &str| factory.resolve_presets(spec, &LmPolicy::default());

        let thinking = policy("qwen/qwen3-0.6b").unwrap();
        assert_eq!(thinking.presets, ["thinking"]);
        let g = &thinking.config.generation;
        assert_eq!(g.stop_ids, [151645, 151643]);
        assert_eq!(g.template_kwargs["enable_thinking"], true);
        assert_eq!(
            g.sampling,
            Some(SamplingPolicy {
                temperature: 0.6,
                top_k: Some(20),
                top_p: Some(0.95),
                min_p: None,
            })
        );

        let fast = policy("qwen/qwen3-8b[no-thinking]").unwrap();
        let g = &fast.config.generation;
        assert_eq!(g.template_kwargs["enable_thinking"], false);
        assert_eq!(
            g.sampling,
            Some(SamplingPolicy {
                temperature: 0.7,
                top_k: Some(20),
                top_p: Some(0.8),
                min_p: Some(0.0),
            })
        );

        for row in [
            "qwen/qwen3-0.6b-base",
            "qwen/qwen3-4b-instruct-2507",
            "qwen/qwen3guard-gen-4b",
        ] {
            // A fixed mode: `no-thinking` applies, and adds nothing; `thinking`
            // is refused, with why.
            let r = policy(row).unwrap();
            assert_eq!(r.presets, ["no-thinking"], "{row}");
            assert!(!r.config.generation.stop_ids.is_empty(), "{row}");
            assert!(r.config.generation.template_kwargs.is_empty(), "{row}");
            ErrorMatcher::constraint()
                .blame(BunsenBlame::User)
                .message_contains("fixed at `no-thinking`")
                .assert_err(&policy(&format!("{row}[thinking]")));
        }
    }

    /// Every `OLMoE` row stops at its `generation_config.json`'s
    /// `eos_token_id` (50279, whichever token the release names it), and
    /// decodes greedily; the chat rows carry their `tokenizer_config.json`'s
    /// chat template, the base rows none; a revision of a row, its shards
    /// unpinned until it is resolved, has its row's presets.
    #[test]
    fn test_the_olmoe_generation_presets() {
        use crate::kits::language::generation::attention_lm::pretrained::default_olmoe_factory;

        let factory = default_olmoe_factory();
        for (row, chat) in [
            ("olmoe-1b-7b-0924", false),
            ("olmoe-1b-7b-0924-sft", true),
            ("olmoe-1b-7b-0924-instruct", true),
            ("olmoe-1b-7b-0125", false),
            ("olmoe-1b-7b-0125-dpo", true),
            ("olmoe-1b-7b-0125-instruct", true),
            ("olmoe-1b-7b-0924@step10000-tokens41B", false),
            ("olmoe-1b-7b-0125-instruct@step_40", true),
        ] {
            let generation = factory
                .resolve_presets(row, &LmPolicy::default())
                .unwrap_or_else(|e| panic!("{row}: {e}"))
                .config
                .generation;
            assert_eq!(generation.stop_ids, [50_279], "{row}");
            assert!(generation.sampling.is_none(), "{row}");
            assert_eq!(generation.chat_template.is_some(), chat, "{row}");
        }
    }
}
