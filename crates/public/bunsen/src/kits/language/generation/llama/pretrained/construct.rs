//! # Constructing a Llama pretrained
use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::Device,
};

use super::{
    CHECKPOINT,
    LLAMA_KIT,
};
use crate::{
    blocks::transformers::models::language_decoder::LmDecoderModel,
    data::{
        catalog::presets::ResolvedPresetSet,
        formats::{
            LoadPolicy,
            NamedTensorsApplied,
        },
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::{
        language::generation::llama::{
            LlamaContractConfig,
            interop::transformers::{
                check_llama_tensors,
                llama_config,
                load_llama,
            },
        },
        support::{
            construct::LmConstruct,
            pretrained::{
                ProbeSpec,
                TransformersLmKit,
                probe_loaded,
            },
            transformers::interop::TransformersConfigJson,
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
/// [`ConstructInit`](crate::data::builds::ConstructInit) hook, by
/// [`TransformersLmKit`].
/// [`default_llama_factory`](super::default_llama_factory) attaches it; a
/// caller never builds one.
#[derive(Clone, Debug, Default)]
pub struct LlamaConstructConfig;

impl TransformersLmKit for LlamaConstructConfig {
    type Config = LlamaContractConfig;
    type Model = LmDecoderModel;

    const CHECKPOINT: &'static str = CHECKPOINT;
    const KIT: &'static str = LLAMA_KIT;
    const NAME: &'static str = "Llama";

    fn config(c: &TransformersConfigJson) -> BunsenResult<LlamaContractConfig> {
        llama_config(c)
    }

    fn load(
        loaded: &LoadedResourceSet,
        config: &LlamaContractConfig,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<LmDecoderModel> {
        load_llama(loaded, config, device, policy)
    }

    /// `tensors`, a checkpoint's header, held to `model`
    /// ([`check_llama_tensors`]).
    fn check_tensors(
        _config: &LlamaContractConfig,
        model: &LmDecoderModel,
        tensors: Vec<PackTensor>,
    ) -> BunsenResult<NamedTensorsApplied> {
        check_llama_tensors(model, tensors)
    }

    /// The presets of a checkpoint no row describes, a given resource set's, as
    /// the catalog builder probes a row's: its `generation_config.json`, when
    /// it has one (the stop tokens and sampling), and the chat template its
    /// `tokenizer_config.json` holds, probed into the base.
    fn probed(loaded: &LoadedResourceSet) -> BunsenResult<ResolvedPresetSet> {
        probe_loaded(
            loaded,
            &[
                ProbeSpec::into_base("generation_config", GENERATION_CONFIG),
                ProbeSpec::into_base("chat_template", TOKENIZER_CONFIG),
            ],
            &ResolvedPresetSet::default(),
        )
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

        let factory = default_llama_factory().unwrap();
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
