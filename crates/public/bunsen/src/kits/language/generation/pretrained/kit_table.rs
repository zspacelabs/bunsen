//! The language model kits' table.

use alloc::{
    boxed::Box,
    string::String,
    sync::Arc,
    vec,
    vec::Vec,
};
use core::fmt::Debug;

use burn::tensor::Device;

use crate::{
    blocks::transformers::models::language_decoder::{
        LmDecoderMeta,
        LmDecoderOps,
    },
    data::{
        builds::{
            BuildFactory,
            BuildProvider,
            BuildRef,
            BuildSummary,
            ConstructInit,
            KitFactory,
        },
        catalog::ResolvedBuild,
        formats::LoadPolicy,
        resources::{
            LoadedResourceSet,
            ResourceCache,
        },
    },
    errors::BunsenResult,
    kits::{
        language::generation::{
            attention_lm::pretrained::{
                DEFAULT_LLAMA_MODEL,
                DEFAULT_OLMOE_MODEL,
                DEFAULT_QWEN3_MODEL,
                default_llama_factory,
                default_olmoe_factory,
                default_qwen3_factory,
            },
            driver::{
                CachedLm,
                DynCachedLm,
            },
            gemma::pretrained::{
                DEFAULT_GEMMA_MODEL,
                default_gemma_factory,
            },
            hybrid_lm::pretrained::{
                DEFAULT_OLMICRO_MODEL,
                DEFAULT_QWEN3_5_MODEL,
                default_olmicro_factory,
                default_qwen3_5_factory,
            },
            mllama::pretrained::{
                DEFAULT_MLLAMA_MODEL,
                default_mllama_factory,
            },
            nanochat::pretrained::{
                DEFAULT_NANOCHAT_MODEL,
                default_nanochat_factory,
            },
        },
        support::construct::LmConstruct,
    },
};

/// One language model kit's pretrained pathway for one upstream layout,
/// type-erased: a [`KitFactory`] with its default checkpoint and the
/// `transformers` architectures it builds, that loads its checkpoints as a
/// [`DynCachedLm`].
pub trait LmKitFactory: KitFactory {
    /// The checkpoint a caller loads from this entry when it names none.
    fn default_model(&self) -> &'static str;

    /// The `transformers` classes it builds, as a repo's `config.json`
    /// names them in `architectures` (`Qwen3ForCausalLM`): what picks this
    /// entry, and so its kit and contract, when a repo is probed
    /// ([`lm_kit_for_architectures`]). None for a kit whose checkpoints are
    /// not `transformers`'.
    fn architectures(&self) -> &'static [&'static str];

    /// The checkpoint `name`, loaded on `device` under `policy`, as any
    /// kit's model; with the build that answered it.
    ///
    /// # Errors
    /// As [`BuildFactory::load`].
    fn load(
        &self,
        name: &str,
        cache: &ResourceCache,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<(Arc<dyn DynCachedLm>, BuildSummary)>;
}

/// A language model kit's factory as a table entry: the factory, its
/// default checkpoint, and the architectures it builds.
#[derive(Clone, Debug)]
pub struct LmKitEntry<H: ConstructInit> {
    /// The kit's factory.
    pub factory: BuildFactory<H>,

    /// The checkpoint it loads when none is named.
    pub default_model: &'static str,

    /// The `transformers` classes it builds.
    pub architectures: &'static [&'static str],
}

impl<H: ConstructInit> KitFactory for LmKitEntry<H> {
    fn kit(&self) -> &'static str {
        KitFactory::kit(&self.factory)
    }

    fn providers(&self) -> Vec<Arc<dyn BuildProvider>> {
        KitFactory::providers(&self.factory)
    }

    fn rows(&self) -> BunsenResult<Vec<(String, ResolvedBuild)>> {
        KitFactory::rows(&self.factory)
    }

    fn lookup(
        &self,
        name: &str,
    ) -> BunsenResult<(String, ResolvedBuild)> {
        KitFactory::lookup(&self.factory, name)
    }

    fn resolve(
        &self,
        name: &str,
        cache: &ResourceCache,
    ) -> BunsenResult<BuildRef> {
        KitFactory::resolve(&self.factory, name, cache)
    }

    fn fetch(
        &self,
        name: &str,
        cache: &ResourceCache,
    ) -> BunsenResult<(String, LoadedResourceSet)> {
        KitFactory::fetch(&self.factory, name, cache)
    }
}

impl<H, M> LmKitFactory for LmKitEntry<H>
where
    H: ConstructInit<Construct = LmConstruct<M>>,
    M: CachedLm + LmDecoderMeta + LmDecoderOps + Debug + Send + Sync + 'static,
    M::State: Send + 'static,
{
    fn default_model(&self) -> &'static str {
        self.default_model
    }

    fn architectures(&self) -> &'static [&'static str] {
        self.architectures
    }

    fn load(
        &self,
        name: &str,
        cache: &ResourceCache,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<(Arc<dyn DynCachedLm>, BuildSummary)> {
        let loaded = self.factory.load(name, cache, device, policy)?;
        Ok((loaded.handle, loaded.summary))
    }
}

/// Every language model kit's entry, in the order a listing shows them and
/// a name is looked up in them. An entry is one loader's factory, one per
/// upstream layout a kit reads: the attention LM kit
/// ([`attention_lm`](crate::kits::language::generation::attention_lm)) is
/// three entries, Qwen3's, Llama's and `OLMoE`'s, and the hybrid LM kit
/// ([`hybrid_lm`](crate::kits::language::generation::hybrid_lm)) two,
/// Qwen3.5's and Olmicro's. Mllama's kit
/// ([`mllama`](crate::kits::language::generation::mllama)) is one: its model
/// decodes text through the table, its cross-attention layers skipped until
/// a caller gives the state images
/// ([`Mllama::set_images`](crate::kits::language::generation::mllama::blocks::Mllama::set_images)).
/// A new kit is one entry here per loader. The language model families
/// ([`lm_families`](super::lm_families)) are not entries: a family's rows are
/// found among every entry's.
///
/// # Errors
/// When a kit's factory doesn't build.
pub fn lm_kit_factories() -> BunsenResult<Vec<Box<dyn LmKitFactory>>> {
    Ok(vec![
        Box::new(LmKitEntry {
            factory: default_qwen3_factory(),
            default_model: DEFAULT_QWEN3_MODEL,
            architectures: &["Qwen3ForCausalLM", "Qwen3MoeForCausalLM"],
        }),
        Box::new(LmKitEntry {
            factory: default_qwen3_5_factory(),
            default_model: DEFAULT_QWEN3_5_MODEL,
            architectures: &[
                "Qwen3_5ForCausalLM",
                "Qwen3_5ForConditionalGeneration",
                "Qwen3_5MoeForCausalLM",
                "Qwen3_5MoeForConditionalGeneration",
            ],
        }),
        Box::new(LmKitEntry {
            factory: default_gemma_factory(),
            default_model: DEFAULT_GEMMA_MODEL,
            architectures: &[
                "GemmaForCausalLM",
                "Gemma2ForCausalLM",
                "Gemma3ForCausalLM",
                "Gemma3ForConditionalGeneration",
            ],
        }),
        Box::new(LmKitEntry {
            factory: default_llama_factory(),
            default_model: DEFAULT_LLAMA_MODEL,
            architectures: &["LlamaForCausalLM"],
        }),
        Box::new(LmKitEntry {
            factory: default_nanochat_factory(),
            default_model: DEFAULT_NANOCHAT_MODEL,
            architectures: &[],
        }),
        Box::new(LmKitEntry {
            factory: default_olmicro_factory(),
            default_model: DEFAULT_OLMICRO_MODEL,
            architectures: &["OlmicroForCausalLM"],
        }),
        Box::new(LmKitEntry {
            factory: default_olmoe_factory(),
            default_model: DEFAULT_OLMOE_MODEL,
            architectures: &["OlmoeForCausalLM"],
        }),
        Box::new(LmKitEntry {
            factory: default_mllama_factory(),
            default_model: DEFAULT_MLLAMA_MODEL,
            architectures: &["MllamaForConditionalGeneration"],
        }),
    ])
}

/// The entry among `kits` that builds one of `architectures` (a probed
/// repo's `config.json` `architectures`); `None` when none does.
pub fn lm_kit_for_architectures<'k>(
    kits: &'k [Box<dyn LmKitFactory>],
    architectures: &[String],
) -> Option<&'k dyn LmKitFactory> {
    kits.iter()
        .find(|kit| {
            architectures
                .iter()
                .any(|a| kit.architectures().contains(&a.as_str()))
        })
        .map(Box::as_ref)
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use super::*;

    /// Each entry lists its default; each `transformers` architecture is
    /// one entry's, and picks it.
    #[test]
    fn test_entries() {
        let kits = lm_kit_factories().unwrap();
        for kit in &kits {
            assert!(
                kit.lookup(kit.default_model()).is_ok(),
                "{}: {}",
                kit.kit(),
                kit.default_model()
            );
            for architecture in kit.architectures() {
                let found = lm_kit_for_architectures(&kits, &[architecture.to_string()]).unwrap();
                assert_eq!(found.default_model(), kit.default_model(), "{architecture}");
            }
        }
        assert!(lm_kit_for_architectures(&kits, &["BertModel".to_string()]).is_none());
    }
}
