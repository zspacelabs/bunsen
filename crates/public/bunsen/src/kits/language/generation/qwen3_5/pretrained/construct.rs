//! # Constructing a Qwen3.5 pretrained
use super::{
    CHECKPOINT,
    DEFAULT_QWEN3_5_MODEL,
    QWEN3_5_CATALOG_CONTRACT,
    QWEN3_5_KIT,
};
use crate::{
    blocks::transformers::models::language_decoder::LmDecoderModel,
    burner::module::Rekey,
    errors::BunsenResult,
    kits::{
        language::generation::{
            hybrid_lm::HybridLmContractConfig,
            qwen3_5::interop::transformers::{
                qwen3_5_config,
                qwen3_5_rekey,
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

/// The end of the text, which a Qwen3.5 chat model's stop tokens hold beside
/// its `eos_token` (`<|im_end|>`, a turn's end).
pub const END_OF_TEXT: &str = "<|endoftext|>";

/// How a Qwen3.5 pretrained is built: its safetensors checkpoint (one file or
/// shards) read into the geometry its `config.json` gives
/// ([`qwen3_5_config`]),
/// in the dtype the load policy resolves; bundled with the positions the
/// `config.json` says it was trained on, and every file of the checkpoint by
/// its key.
///
/// The Qwen3.5 kit's construct config: its
/// [`ConstructInit`](crate::data::builds::ConstructInit) hook, by the
/// [`TransformersLmKit`](crate::kits::support::pretrained::TransformersLmKit)
/// it has as a [`TransformersLmDecoderKit`].
/// [`default_qwen3_5_factory`](super::default_qwen3_5_factory) attaches it; a
/// caller never builds one.
#[derive(Clone, Debug, Default)]
pub struct Qwen3_5ConstructConfig;

impl TransformersLmDecoderKit for Qwen3_5ConstructConfig {
    type Config = HybridLmContractConfig;

    const CATALOG_CONTRACT: &'static str = QWEN3_5_CATALOG_CONTRACT;
    const CHECKPOINT: &'static str = CHECKPOINT;
    const DEFAULT_MODEL: &'static str = DEFAULT_QWEN3_5_MODEL;
    const KIT: &'static str = QWEN3_5_KIT;
    const NAME: &'static str = "Qwen3.5";

    fn config(c: &TransformersConfigJson) -> BunsenResult<HybridLmContractConfig> {
        qwen3_5_config(c)
    }

    /// [`qwen3_5_rekey`] of `config`.
    fn rekey(
        config: &HybridLmContractConfig,
        _model: &LmDecoderModel,
    ) -> Rekey {
        qwen3_5_rekey(config)
    }

    /// Its `generation_config.json`, when it has one; its
    /// `tokenizer_config.json`'s `eos_token` and [`END_OF_TEXT`] (the stop
    /// tokens, joined) and chat template; and its `chat_template.jinja`, when
    /// it has one; probed into the base.
    fn probes() -> Vec<ProbeSpec> {
        vec![
            ProbeSpec::into_base("generation_config", GENERATION_CONFIG),
            ProbeSpec::into_base("tokenizer_config", TOKENIZER_CONFIG),
            ProbeSpec::into_base("tokenizer_config", TOKENIZER_CONFIG).with_token(END_OF_TEXT),
            ProbeSpec::into_base("chat_template", TOKENIZER_CONFIG),
            ProbeSpec::into_base("chat_template", CHAT_TEMPLATE),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::builds::ConstructInit,
        errors::testing::ErrorMatcher,
        kits::{
            language::generation::qwen3_5::pretrained::default_qwen3_5_factory,
            support::construct::LmPolicy,
        },
    };

    /// A small and a larger Qwen3.5 row's resources pick the hook; a sharded
    /// checkpoint of another format (`gguf`) is `Unsupported`.
    #[test]
    fn test_the_hook_follows_the_kind() {
        Qwen3_5ConstructConfig::for_resource_set(
            &crate::data::catalog::ProcessCatalog::get()
                .unwrap()
                .build("qwen/qwen3.5-0.8b")
                .unwrap()
                .resource_set(),
        )
        .unwrap();
        Qwen3_5ConstructConfig::for_resource_set(
            &crate::data::catalog::ProcessCatalog::get()
                .unwrap()
                .build("qwen/qwen3.5-9b")
                .unwrap()
                .resource_set(),
        )
        .unwrap();
        let mut gguf = crate::data::catalog::ProcessCatalog::get()
            .unwrap()
            .build("qwen/qwen3.5-0.8b")
            .unwrap()
            .resource_set();
        gguf.resources.get_mut("checkpoint.index").unwrap().format = Some("gguf".to_string());
        ErrorMatcher::unsupported()
            .message_contains("gguf")
            .assert_err(&Qwen3_5ConstructConfig::for_resource_set(&gguf));
    }

    /// Every row stops where its `tokenizer_config.json` says: a chat row at
    /// `<|im_end|>` (248046, its `eos_token`) and [`END_OF_TEXT`] (248044), a
    /// `-base` row at its `eos_token`, `<|endoftext|>`. A chat row does by
    /// default what its own template does unset, under the card's sampling
    /// for it: the 0.8B and 2B answer at once, the 4B and 9B think; the
    /// `thinking-mode` axis switches either.
    #[test]
    fn test_the_generation_presets() {
        let factory = default_qwen3_5_factory();
        let resolve = |spec: &str| {
            factory
                .resolve_presets(spec, &LmPolicy::default())
                .unwrap_or_else(|e| panic!("{spec}: {e}"))
                .config
                .generation
        };
        let thinks = |g: &crate::kits::support::model_config::GenerationPolicy| {
            g.template_kwargs["enable_thinking"].as_bool().unwrap()
        };
        let top_p = |g: &crate::kits::support::model_config::GenerationPolicy| {
            g.sampling.as_ref().unwrap().top_p
        };
        for (row, thinking) in [
            ("qwen3.5-0.8b", false),
            ("qwen3.5-2b", false),
            ("qwen3.5-4b", true),
            ("qwen3.5-9b", true),
        ] {
            let chat = resolve(row);
            assert_eq!(chat.stop_ids, [248_046, 248_044], "{row}");
            assert_eq!(thinks(&chat), thinking, "{row}: by default");
            assert_eq!(
                top_p(&chat),
                Some(if thinking { 0.95 } else { 1.0 }),
                "{row}"
            );
            let base = resolve(&format!("{row}-base"));
            assert_eq!(base.stop_ids, [248_044], "{row}-base");
        }
        assert!(thinks(&resolve("qwen3.5-0.8b[thinking]")));
        let quick = resolve("qwen3.5-9b[no-thinking]");
        assert!(!thinks(&quick));
        assert_eq!(top_p(&quick), Some(1.0));
    }
}

pub use crate::kits::support::construct::{
    CHAT_TEMPLATE,
    GENERATION_CONFIG,
    TOKENIZER,
    TOKENIZER_CONFIG,
};

/// A Qwen3.5 model, the positions it was trained on, and its checkpoint's
/// other files, unread: what a pretrained loads to ([`LmConstruct`]).
pub type Qwen3_5Construct = LmConstruct<LmDecoderModel>;
