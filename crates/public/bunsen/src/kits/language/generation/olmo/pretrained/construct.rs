//! # Constructing an `OLMo` pretrained
use super::{
    CHECKPOINT,
    DEFAULT_OLMICRO_MODEL,
    OLMICRO_CATALOG_CONTRACT,
    OLMO_KIT,
};
use crate::{
    blocks::transformers::models::language_decoder::LmDecoderModel,
    burner::module::Rekey,
    data::builds::CONFIG,
    errors::BunsenResult,
    kits::{
        language::generation::{
            hybrid_lm::HybridLmContractConfig,
            olmo::interop::transformers::{
                olmicro_config,
                olmicro_rekey,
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

/// How an Olmicro pretrained is built: its safetensors checkpoint (one file or
/// shards) read into the geometry its `config.json` gives
/// ([`olmicro_config`]), in the dtype the
/// load policy resolves; bundled with the positions the `config.json` says
/// it was trained on, and every file of the checkpoint by its key.
///
/// The `OLMo` kit's Olmicro construct config: its
/// [`ConstructInit`](crate::data::builds::ConstructInit) hook, by the
/// [`TransformersLmKit`](crate::kits::support::pretrained::TransformersLmKit)
/// it has as a [`TransformersLmDecoderKit`].
/// [`default_olmicro_factory`](super::default_olmicro_factory) attaches it; a
/// caller never builds one.
#[derive(Clone, Debug, Default)]
pub struct OlmicroConstructConfig;

impl TransformersLmDecoderKit for OlmicroConstructConfig {
    type Config = HybridLmContractConfig;

    const CATALOG_CONTRACT: &'static str = OLMICRO_CATALOG_CONTRACT;
    const CHECKPOINT: &'static str = CHECKPOINT;
    const DEFAULT_MODEL: &'static str = DEFAULT_OLMICRO_MODEL;
    const KIT: &'static str = OLMO_KIT;
    const NAME: &'static str = "Olmicro";

    fn config(c: &TransformersConfigJson) -> BunsenResult<HybridLmContractConfig> {
        olmicro_config(c)
    }

    /// [`olmicro_rekey`].
    fn rekey(
        _config: &HybridLmContractConfig,
        _model: &LmDecoderModel,
    ) -> Rekey {
        olmicro_rekey()
    }

    /// Its `config.json` read as a `generation_config.json` (its
    /// `eos_token_id`, the stop token, and the argmax), as `transformers`
    /// derives the generation config of a repo that has none from the
    /// model's; probed into the base.
    fn probes() -> Vec<ProbeSpec> {
        vec![ProbeSpec::into_base("generation_config", CONFIG)]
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
        let catalog = crate::data::catalog::ProcessCatalog::get().unwrap();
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
        let factory = default_olmicro_factory();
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
}
