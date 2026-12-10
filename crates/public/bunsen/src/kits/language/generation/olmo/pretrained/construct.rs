//! # Constructing an `OLMo` pretrained
use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::Device,
};

use super::{
    CHECKPOINT,
    OLMO_KIT,
};
use crate::{
    blocks::transformers::models::language_decoder::LmDecoderModel,
    data::{
        builds::CONFIG,
        catalog::presets::ResolvedPresetSet,
        formats::{
            LoadPolicy,
            NamedTensorsApplied,
        },
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::{
        language::generation::olmo::{
            OlmicroContractConfig,
            OlmoeContractConfig,
            interop::transformers::{
                check_olmicro_tensors,
                check_olmoe_tensors,
                load_olmicro,
                load_olmoe,
                olmicro_config,
                olmoe_config,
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

/// How an Olmicro pretrained is built: its safetensors checkpoint (one file or
/// shards) read into the geometry its `config.json` gives
/// ([`olmicro_config`]), or else the prefab its row names, in the dtype the
/// load policy resolves; bundled with the positions the `config.json` says
/// it was trained on, and every file of the checkpoint by its key.
///
/// The `OLMo` kit's Olmicro construct config: its
/// [`ConstructInit`](crate::data::builds::ConstructInit) hook, by
/// [`TransformersLmKit`].
/// [`default_olmicro_factory`](super::default_olmicro_factory) attaches it; a
/// caller never builds one.
#[derive(Clone, Debug, Default)]
pub struct OlmicroConstructConfig;

impl TransformersLmKit for OlmicroConstructConfig {
    type Config = OlmicroContractConfig;
    type Model = LmDecoderModel;

    const CHECKPOINT: &'static str = CHECKPOINT;
    const KIT: &'static str = OLMO_KIT;
    const NAME: &'static str = "Olmicro";

    fn config(c: &TransformersConfigJson) -> BunsenResult<OlmicroContractConfig> {
        olmicro_config(c)
    }

    fn load(
        loaded: &LoadedResourceSet,
        config: &OlmicroContractConfig,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<LmDecoderModel> {
        load_olmicro(loaded, config, device, policy)
    }

    /// `tensors`, a checkpoint's header, held to `model`
    /// ([`check_olmicro_tensors`]).
    fn check_tensors(
        _config: &OlmicroContractConfig,
        model: &LmDecoderModel,
        tensors: Vec<PackTensor>,
    ) -> BunsenResult<NamedTensorsApplied> {
        check_olmicro_tensors(model, tensors)
    }

    /// The presets of a checkpoint no row describes, an `hf:` repo's, as the
    /// catalog builder probes a row's: its `config.json` read as a
    /// `generation_config.json` (its `eos_token_id`, the stop token, and the
    /// argmax), as `transformers` derives the generation config of a repo
    /// that has none from the model's; probed into the base.
    fn probed(loaded: &LoadedResourceSet) -> BunsenResult<ResolvedPresetSet> {
        probe_loaded(
            loaded,
            &[ProbeSpec::into_base("generation_config", CONFIG)],
            &ResolvedPresetSet::default(),
        )
    }
}

/// How an `OLMoE` pretrained is built: its safetensors checkpoint (one file
/// or shards) read into the geometry its `config.json` gives
/// ([`olmoe_config`]), its experts stacked, in the dtype the load policy
/// resolves; bundled with the positions the `config.json` says it was
/// trained on, and every file of the checkpoint by its key.
///
/// The `OLMo` kit's `OLMoE` construct config: its
/// [`ConstructInit`](crate::data::builds::ConstructInit) hook, by
/// [`TransformersLmKit`]. A caller never builds one.
#[derive(Clone, Debug, Default)]
pub struct OlmoeConstructConfig;

impl TransformersLmKit for OlmoeConstructConfig {
    type Config = OlmoeContractConfig;
    type Model = LmDecoderModel;

    const CHECKPOINT: &'static str = CHECKPOINT;
    const KIT: &'static str = OLMO_KIT;
    const NAME: &'static str = "OLMoE";

    fn config(c: &TransformersConfigJson) -> BunsenResult<OlmoeContractConfig> {
        olmoe_config(c)
    }

    fn load(
        loaded: &LoadedResourceSet,
        config: &OlmoeContractConfig,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<LmDecoderModel> {
        load_olmoe(loaded, config, device, policy)
    }

    /// `tensors`, a checkpoint's header, held to `model`
    /// ([`check_olmoe_tensors`]).
    fn check_tensors(
        _config: &OlmoeContractConfig,
        model: &LmDecoderModel,
        tensors: Vec<PackTensor>,
    ) -> BunsenResult<NamedTensorsApplied> {
        check_olmoe_tensors(model, tensors)
    }

    /// The presets of a checkpoint no row describes, an `hf:` repo's, as the
    /// catalog builder probes a row's: its `generation_config.json`, when it
    /// has one (the stop token), and the chat template its
    /// `tokenizer_config.json` holds, when it has one; probed into the base.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::builds::ConstructInit,
        kits::{
            language::generation::olmo::pretrained::default_olmicro_factory,
            support::construct::LmPolicy,
        },
    };

    /// A small and a large row's resources pick the hook.
    #[test]
    fn test_the_hook_follows_the_kind() {
        let catalog = crate::data::catalog::BuiltinCatalog::get().unwrap();
        for row in [
            "allenai/olmicro/olmicro-275m-base",
            "allenai/olmicro/olmicro-2.7b-base",
        ] {
            OlmicroConstructConfig::for_resource_set(&catalog.build(row).unwrap().resource_set())
                .unwrap();
        }
    }

    /// Every row stops at its `config.json`'s `eos_token_id`,
    /// `<|endoftext|>` (100257), and has no chat template; a revision of a
    /// row has its presets.
    #[test]
    fn test_the_generation_presets() {
        let factory = default_olmicro_factory().unwrap();
        for row in [
            "olmicro-275m-base",
            "olmicro-810m-base",
            "olmicro-2.7b-base",
            "olmicro-275m-base@stage1-step0161186",
        ] {
            let generation = factory
                .resolve_presets(row, &LmPolicy::default())
                .unwrap_or_else(|e| panic!("{row}: {e}"))
                .config
                .generation;
            assert_eq!(generation.stop_ids, [100_257], "{row}");
            assert!(generation.chat_template.is_none(), "{row}");
        }
    }

    /// Every `OLMoE` row stops at its `generation_config.json`'s
    /// `eos_token_id` (50279, whichever token the release names it), and
    /// decodes greedily; the chat rows carry their `tokenizer_config.json`'s
    /// chat template, the base rows none; a revision of a row, its shards
    /// unpinned until it is resolved, has its row's presets.
    #[test]
    fn test_the_olmoe_generation_presets() {
        use crate::kits::language::generation::olmo::pretrained::default_olmoe_factory;

        let factory = default_olmoe_factory().unwrap();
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

pub use crate::kits::support::construct::{
    GENERATION_CONFIG,
    TOKENIZER,
    TOKENIZER_CONFIG,
};

/// An `OLMo`-family model, the positions it was trained on, and its
/// checkpoint's other files, unread: what a pretrained loads to
/// ([`LmConstruct`]).
pub type OlmoConstruct = LmConstruct<LmDecoderModel>;
