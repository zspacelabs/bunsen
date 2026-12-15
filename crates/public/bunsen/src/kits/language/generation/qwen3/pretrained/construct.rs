//! # Constructing a Qwen3 pretrained
use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::Device,
};

use super::{
    CHECKPOINT,
    QWEN3_KIT,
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
        language::generation::qwen3::{
            Qwen3ContractConfig,
            interop::transformers::{
                check_qwen3_tensors,
                load_qwen3,
                qwen3_config,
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

/// How a Qwen3 pretrained is built: its safetensors checkpoint (one file or
/// shards) read into the geometry its `config.json` gives
/// ([`qwen3_config`]), in
/// the dtype the load policy resolves; bundled with the positions the
/// `config.json` says it was trained on, and every file of the checkpoint by
/// its key.
///
/// The Qwen3 kit's construct config: its
/// [`ConstructInit`](crate::data::builds::ConstructInit) hook, by
/// [`TransformersLmKit`].
/// [`default_qwen3_factory`](super::default_qwen3_factory) attaches it; a
/// caller never builds one.
#[derive(Clone, Debug, Default)]
pub struct Qwen3ConstructConfig;

impl TransformersLmKit for Qwen3ConstructConfig {
    type Config = Qwen3ContractConfig;
    type Model = LmDecoderModel;

    const CHECKPOINT: &'static str = CHECKPOINT;
    const KIT: &'static str = QWEN3_KIT;
    const NAME: &'static str = "Qwen3";

    fn config(c: &TransformersConfigJson) -> BunsenResult<Qwen3ContractConfig> {
        qwen3_config(c, false)
    }

    fn load(
        loaded: &LoadedResourceSet,
        config: &Qwen3ContractConfig,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<LmDecoderModel> {
        load_qwen3(loaded, config, device, policy)
    }

    /// `tensors`, a checkpoint's header, held to `model`
    /// ([`check_qwen3_tensors`]).
    fn check_tensors(
        _config: &Qwen3ContractConfig,
        model: &LmDecoderModel,
        tensors: Vec<PackTensor>,
    ) -> BunsenResult<NamedTensorsApplied> {
        check_qwen3_tensors(model, tensors)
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

        let factory = default_qwen3_factory().unwrap();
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
