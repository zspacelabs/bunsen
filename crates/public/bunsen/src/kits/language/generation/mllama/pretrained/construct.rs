//! # Constructing an Mllama pretrained
use burn::tensor::Device;

use super::{
    CHECKPOINT,
    MLLAMA_KIT,
};
pub use crate::kits::support::construct::{
    GENERATION_CONFIG,
    TOKENIZER,
    TOKENIZER_CONFIG,
};
use crate::{
    data::{
        catalog::presets::ResolvedPresetSet,
        formats::LoadPolicy,
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::{
        language::generation::mllama::{
            blocks::{
                Mllama,
                MllamaConfig,
            },
            interop::transformers::{
                load_mllama,
                mllama_config,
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

/// The key of a row's `preprocessor_config.json`: the image processor's
/// tiles and normalization.
pub const PREPROCESSOR_CONFIG: &str = "preprocessor_config";

/// How an Mllama pretrained is built: its safetensors checkpoint (one file or
/// shards) read into the geometry its `config.json` gives ([`mllama_config`]),
/// in the dtype the load policy resolves; bundled with the positions its
/// text model was trained on, and every file of the checkpoint by its key.
///
/// The Mllama kit's construct config: its
/// [`ConstructInit`](crate::data::builds::ConstructInit) hook, by
/// [`TransformersLmKit`].
/// [`default_mllama_factory`](super::default_mllama_factory) attaches it; a
/// caller never builds one.
#[derive(Clone, Debug, Default)]
pub struct MllamaConstructConfig;

impl TransformersLmKit for MllamaConstructConfig {
    type Config = MllamaConfig;
    type Model = Mllama;

    const CHECKPOINT: &'static str = CHECKPOINT;
    const KIT: &'static str = MLLAMA_KIT;
    const NAME: &'static str = "Mllama";

    fn config(c: &TransformersConfigJson) -> BunsenResult<MllamaConfig> {
        mllama_config(c)
    }

    fn load(
        loaded: &LoadedResourceSet,
        config: &MllamaConfig,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<Mllama> {
        load_mllama(loaded, config, device, policy)
    }

    /// The presets of a checkpoint no row describes, a given resource set's, as
    /// the catalog builder probes a row's: its `generation_config.json`, when
    /// it has one, and the chat template its `tokenizer_config.json` holds,
    /// probed into the base.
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

/// An Mllama model, the positions its text model was trained on, and its
/// checkpoint's other files, unread (the tokenizer's, the generation's, the
/// image processor's): what a pretrained loads to ([`LmConstruct`]).
///
/// [`default_mllama_factory`](super::default_mllama_factory) builds one from
/// a name.
pub type MllamaConstruct = LmConstruct<Mllama>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::builds::ConstructInit,
        errors::testing::ErrorMatcher,
        kits::support::construct::LmPolicy,
    };

    /// A sharded row's resources pick the hook; a checkpoint of another
    /// format (`gguf`) is `Unsupported`.
    #[test]
    fn test_the_hook_follows_the_kind() {
        let mut row = crate::data::catalog::ProcessCatalog::get()
            .unwrap()
            .build("meta/llama-3.2-11b-vision-instruct")
            .unwrap()
            .resource_set();
        MllamaConstructConfig::for_resource_set(&row).unwrap();
        row.resources
            .get_mut(&format!("{CHECKPOINT}.index"))
            .unwrap()
            .format = Some("gguf".to_string());
        ErrorMatcher::unsupported()
            .message_contains("gguf")
            .assert_err(&MllamaConstructConfig::for_resource_set(&row));
    }

    /// Both rows stop where their `generation_config.json` says; the Instruct
    /// row samples at temperature 0.6, top-p 0.9, and its template is its
    /// `tokenizer_config.json`'s; the pretrained row names no sampling and
    /// has no template. Both read content parts. No row thinks.
    #[test]
    fn test_the_generation_presets() {
        use crate::kits::{
            language::generation::mllama::pretrained::default_mllama_factory,
            support::model_config::{
                MessageContent,
                SamplingPolicy,
            },
        };
        let factory = default_mllama_factory().unwrap();
        let sampled = Some(SamplingPolicy {
            temperature: 0.6,
            top_k: None,
            top_p: Some(0.9),
            min_p: None,
        });
        for (row, stops, sampling, chat) in [
            ("meta/llama-3.2-11b-vision", &[128001][..], None, false),
            (
                "meta/llama-3.2-11b-vision-instruct",
                &[128001, 128008, 128009],
                sampled,
                true,
            ),
        ] {
            let r = factory.resolve_presets(row, &LmPolicy::default()).unwrap();
            assert_eq!(r.presets, ["no-thinking"], "{row}");
            let g = &r.config.generation;
            assert_eq!(g.stop_ids, stops, "{row}");
            assert_eq!(g.sampling, sampling, "{row}");
            assert_eq!(g.chat_template.is_some(), chat, "{row}");
            assert_eq!(g.message_content, MessageContent::Parts, "{row}");
        }
    }
}
