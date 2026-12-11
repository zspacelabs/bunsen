//! The chat model families, and each one's own generation flags.

use std::sync::Arc;

use bunsen::{
    burner::device::DeviceSession,
    data::{
        builds::{
            BuildFactory,
            BuildProvider,
            BuildSummary,
            CATALOG,
            ConstructInit,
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
            gemma::pretrained::{
                DEFAULT_GEMMA_MODEL,
                GEMMA_KIT,
                default_gemma_factory,
            },
            llama::pretrained::{
                DEFAULT_LLAMA_MODEL,
                LLAMA_KIT,
                default_llama_factory,
            },
            nanochat::pretrained::{
                DEFAULT_NANOCHAT_MODEL,
                NANOCHAT_KIT,
                default_nanochat_factory,
            },
            olmo::pretrained::{
                DEFAULT_OLMOE_MODEL,
                OLMO_KIT,
                default_olmoe_factory,
            },
            qwen3::pretrained::{
                DEFAULT_QWEN3_MODEL,
                QWEN3_KIT,
                default_qwen3_factory,
            },
            qwen3_5::pretrained::{
                DEFAULT_QWEN3_5_MODEL,
                QWEN3_5_KIT,
                default_qwen3_5_factory,
            },
        },
        support::construct::LmPolicy,
    },
};

use crate::chat::{
    ChatModel,
    no_chat_template,
};

/// Refuses a built-in checkpoint none of whose presets names a chat
/// template, before anything of it is fetched. An `hf:` repo's template is
/// found in its files, so it is checked when it loads.
pub fn require_template<H: ConstructInit>(
    factory: &BuildFactory<H>,
    name: &str,
) -> BunsenResult<()> {
    let (provider, _) = factory.lookup(name)?;
    if provider != CATALOG {
        return Ok(());
    }
    let resolved = factory.resolve_presets(name, &LmPolicy::default())?;
    match resolved.config.generation.chat_template {
        Some(_) => Ok(()),
        None => Err(no_chat_template(name)),
    }
}

/// A model family: one kit, its factory, and its default checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatModelFamily {
    /// Qwen's Qwen3.
    Qwen3,

    /// Qwen's dense Qwen3.5.
    Qwen3_5,

    /// Google's Gemma.
    Gemma,

    /// Meta's Llama.
    Llama,

    /// Andrej Karpathy's nanochat.
    NanoChat,

    /// Ai2's `OLMoE` chat models (the `olmo` kit's).
    Olmo,
}

impl ChatModelFamily {
    /// Every family.
    pub const ALL: [ChatModelFamily; 6] = [
        ChatModelFamily::Qwen3,
        ChatModelFamily::Qwen3_5,
        ChatModelFamily::Gemma,
        ChatModelFamily::Llama,
        ChatModelFamily::NanoChat,
        ChatModelFamily::Olmo,
    ];

    /// The family's command name.
    pub fn name(self) -> &'static str {
        match self {
            ChatModelFamily::Qwen3 => "qwen3",
            ChatModelFamily::Qwen3_5 => "qwen3.5",
            ChatModelFamily::Gemma => "gemma",
            ChatModelFamily::Llama => "llama",
            ChatModelFamily::NanoChat => "nanochat",
            ChatModelFamily::Olmo => "olmo",
        }
    }

    /// The checkpoint `--model` names when it is not given.
    pub fn default_model(self) -> &'static str {
        match self {
            ChatModelFamily::Qwen3 => DEFAULT_QWEN3_MODEL,
            ChatModelFamily::Qwen3_5 => DEFAULT_QWEN3_5_MODEL,
            ChatModelFamily::Gemma => DEFAULT_GEMMA_MODEL,
            ChatModelFamily::Llama => DEFAULT_LLAMA_MODEL,
            ChatModelFamily::NanoChat => DEFAULT_NANOCHAT_MODEL,
            ChatModelFamily::Olmo => DEFAULT_OLMOE_MODEL,
        }
    }

    /// The kit's segment of the resource cache.
    pub fn cache_kit(self) -> &'static str {
        match self {
            ChatModelFamily::Qwen3 => QWEN3_KIT,
            ChatModelFamily::Qwen3_5 => QWEN3_5_KIT,
            ChatModelFamily::Gemma => GEMMA_KIT,
            ChatModelFamily::Llama => LLAMA_KIT,
            ChatModelFamily::NanoChat => NANOCHAT_KIT,
            ChatModelFamily::Olmo => OLMO_KIT,
        }
    }

    /// The family's providers, in search order.
    pub fn providers(self) -> BunsenResult<Vec<Arc<dyn BuildProvider>>> {
        fn of<H: ConstructInit>(factory: BuildFactory<H>) -> Vec<Arc<dyn BuildProvider>> {
            factory.providers().to_vec()
        }
        Ok(match self {
            ChatModelFamily::Qwen3 => of(default_qwen3_factory()?),
            ChatModelFamily::Qwen3_5 => of(default_qwen3_5_factory()?),
            ChatModelFamily::Gemma => of(default_gemma_factory()?),
            ChatModelFamily::Llama => of(default_llama_factory()?),
            ChatModelFamily::NanoChat => of(default_nanochat_factory()?),
            ChatModelFamily::Olmo => of(default_olmoe_factory()?),
        })
    }

    /// The family's checkpoints by name: each row, by its id.
    pub fn rows(self) -> BunsenResult<Vec<(String, ResolvedBuild)>> {
        match self {
            ChatModelFamily::Qwen3 => default_qwen3_factory()?.rows(),
            ChatModelFamily::Qwen3_5 => default_qwen3_5_factory()?.rows(),
            ChatModelFamily::Gemma => default_gemma_factory()?.rows(),
            ChatModelFamily::Llama => default_llama_factory()?.rows(),
            ChatModelFamily::NanoChat => default_nanochat_factory()?.rows(),
            ChatModelFamily::Olmo => default_olmoe_factory()?.rows(),
        }
    }

    /// Loads `name` on `device` under `policy`, through `cache`; with the
    /// build that answered it, and the presets its hook applied.
    pub fn load(
        self,
        name: &str,
        cache: &ResourceCache,
        device: &DeviceSession,
        policy: LoadPolicy,
    ) -> BunsenResult<(Arc<ChatModel>, BuildSummary)> {
        Ok(match self {
            ChatModelFamily::Qwen3 => {
                let factory = default_qwen3_factory()?;
                require_template(&factory, name)?;
                let loaded = factory.load(name, cache, device, policy)?;
                (
                    Arc::new(ChatModel::from_construct(loaded.handle)?),
                    loaded.summary,
                )
            }
            ChatModelFamily::Qwen3_5 => {
                let factory = default_qwen3_5_factory()?;
                require_template(&factory, name)?;
                let loaded = factory.load(name, cache, device, policy)?;
                (
                    Arc::new(ChatModel::from_construct(loaded.handle)?),
                    loaded.summary,
                )
            }
            ChatModelFamily::Gemma => {
                let factory = default_gemma_factory()?;
                require_template(&factory, name)?;
                let loaded = factory.load(name, cache, device, policy)?;
                (
                    Arc::new(ChatModel::from_construct(loaded.handle)?),
                    loaded.summary,
                )
            }
            ChatModelFamily::Llama => {
                let factory = default_llama_factory()?;
                require_template(&factory, name)?;
                let loaded = factory.load(name, cache, device, policy)?;
                (
                    Arc::new(ChatModel::from_construct(loaded.handle)?),
                    loaded.summary,
                )
            }
            ChatModelFamily::NanoChat => {
                let loaded = default_nanochat_factory()?.load(name, cache, device, policy)?;
                (
                    Arc::new(ChatModel::from_construct(loaded.handle)?),
                    loaded.summary,
                )
            }
            ChatModelFamily::Olmo => {
                let factory = default_olmoe_factory()?;
                require_template(&factory, name)?;
                let loaded = factory.load(name, cache, device, policy)?;
                (
                    Arc::new(ChatModel::from_construct(loaded.handle)?),
                    loaded.summary,
                )
            }
        })
    }

    /// Brings every file of `name` into `cache`: the build's id, and what
    /// the cache holds for it.
    ///
    /// # Errors
    /// As the factory's [`fetch`](bunsen::data::builds::BuildFactory::fetch).
    pub fn fetch(
        self,
        name: &str,
        cache: &ResourceCache,
    ) -> BunsenResult<(String, LoadedResourceSet)> {
        match self {
            ChatModelFamily::Qwen3 => default_qwen3_factory()?.fetch(name, cache),
            ChatModelFamily::Qwen3_5 => default_qwen3_5_factory()?.fetch(name, cache),
            ChatModelFamily::Gemma => default_gemma_factory()?.fetch(name, cache),
            ChatModelFamily::Llama => default_llama_factory()?.fetch(name, cache),
            ChatModelFamily::NanoChat => default_nanochat_factory()?.fetch(name, cache),
            ChatModelFamily::Olmo => default_olmoe_factory()?.fetch(name, cache),
        }
    }
}

/// A family's own generation flags.
pub trait ChatModelFamilyFlags: clap::Args + std::fmt::Debug {
    /// The presets the flags select, each with the flag that selects it:
    /// they keep only the builds that offer them, and are applied to the
    /// chosen one. None for the checkpoint's default.
    fn presets(&self) -> Vec<(&'static str, &'static str)> {
        Vec::new()
    }

    /// Whether a reply's thinking is hidden from the stream.
    fn hide_thinking(&self) -> bool {
        false
    }
}

/// Thinking: Qwen3's own flags.
#[derive(clap::Args, Debug)]
pub struct ChatThinkFlags {
    /// Let the model think first: its `[thinking]` preset.
    ///
    /// Chooses among the checkpoints that offer `[thinking]` (Qwen3's hybrid
    /// models, whose default it is, and Qwen3.5's, which answer at once by
    /// default), and applies it, under the card's thinking sampling: as
    /// `--on thinking`.
    #[arg(long, conflicts_with = "no_think")]
    think: bool,

    /// Ask the model not to think: its `[no-thinking]` preset.
    ///
    /// Chooses among the checkpoints that offer it, under the card's
    /// non-thinking sampling: as `--off thinking`.
    #[arg(long)]
    no_think: bool,

    /// Show the model's thinking as it streams, not just its answer.
    #[arg(long)]
    show_thinking: bool,
}

impl ChatModelFamilyFlags for ChatThinkFlags {
    /// `[thinking]` or `[no-thinking]`: the `thinking-mode` axis, which also
    /// sets the model card's sampling for the mode.
    fn presets(&self) -> Vec<(&'static str, &'static str)> {
        match (self.think, self.no_think) {
            (true, _) => vec![("thinking", "--think")],
            (_, true) => vec![("no-thinking", "--no-think")],
            _ => Vec::new(),
        }
    }

    fn hide_thinking(&self) -> bool {
        !self.show_thinking
    }
}

/// The flags of a family that does not think (Gemma, Llama, nanochat): none.
#[derive(clap::Args, Debug)]
pub struct ChatPlainFlags {}

impl ChatModelFamilyFlags for ChatPlainFlags {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every built-in chat checkpoint has a chat template, a pretrained
    /// Gemma its family's; a pretrained Llama or `OLMoE` has none, and is
    /// refused, as is a lookup whose patch takes a template away, before
    /// anything is fetched.
    #[test]
    fn test_require_template() {
        let gemma = default_gemma_factory().unwrap();
        for id in gemma.ids() {
            require_template(&gemma, &id).unwrap_or_else(|e| panic!("{id}: {e}"));
        }
        let qwen3 = default_qwen3_factory().unwrap();
        for id in qwen3.ids() {
            require_template(&qwen3, &id).unwrap_or_else(|e| panic!("{id}: {e}"));
        }
        let qwen3_5 = default_qwen3_5_factory().unwrap();
        for id in qwen3_5.ids() {
            require_template(&qwen3_5, &id).unwrap_or_else(|e| panic!("{id}: {e}"));
        }
        let llama = default_llama_factory().unwrap();
        for id in llama.ids() {
            // The chat, instruct and guard rows; not the pretrained models.
            let tuned = ["-chat", "-instruct", "guard-"]
                .iter()
                .any(|t| id.contains(t));
            assert_eq!(require_template(&llama, &id).is_ok(), tuned, "{id}");
        }
        let olmoe = default_olmoe_factory().unwrap();
        for id in olmoe.ids() {
            // The SFT, DPO and Instruct rows; not the base models.
            let tuned = ["-sft", "-dpo", "-instruct"].iter().any(|t| id.contains(t));
            assert_eq!(require_template(&olmoe, &id).is_ok(), tuned, "{id}");
        }
        assert!(require_template(&olmoe, DEFAULT_OLMOE_MODEL).is_ok());
        let err =
            require_template(&gemma, "gemma-2b{generation: {chat_template: null}}").unwrap_err();
        assert!(err.to_string().contains("no chat template"), "{err}");
    }
}
