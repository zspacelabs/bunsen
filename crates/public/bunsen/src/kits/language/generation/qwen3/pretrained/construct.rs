//! # Constructing a Qwen3 pretrained
use super::{
    CHECKPOINT,
    DEFAULT_QWEN3_MODEL,
    QWEN3_CATALOG_CONTRACT,
    QWEN3_KIT,
};
use crate::{
    blocks::transformers::models::language_decoder::LmDecoderModel,
    burner::module::Rekey,
    errors::BunsenResult,
    kits::{
        language::generation::{
            attention_lm::AttentionLmContractConfig,
            qwen3::interop::transformers::qwen3_config,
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

/// How a Qwen3 pretrained is built: its safetensors checkpoint (one file or
/// shards) read into the geometry its `config.json` gives
/// ([`qwen3_config`]), in
/// the dtype the load policy resolves; bundled with the positions the
/// `config.json` says it was trained on, and every file of the checkpoint by
/// its key.
///
/// The Qwen3 kit's construct config: its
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
    const KIT: &'static str = QWEN3_KIT;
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

pub use crate::kits::support::construct::{
    GENERATION_CONFIG,
    TOKENIZER,
    TOKENIZER_CONFIG,
};

/// A Qwen3 model, the positions it was trained on, and its checkpoint's
/// other files, unread: what a pretrained loads to
/// ([`LmConstruct`]).
///
/// [`default_qwen3_factory`](super::default_qwen3_factory)
/// builds one from a name.
pub type Qwen3Construct = LmConstruct<LmDecoderModel>;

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

    /// A small and a larger Qwen3 row's resources pick the hook; a checkpoint
    /// of another format (`gguf`) is `Unsupported`.
    #[test]
    fn test_the_hook_follows_the_kind() {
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
    fn test_the_generation_presets() {
        use crate::kits::{
            language::generation::qwen3::pretrained::default_qwen3_factory,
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
}
