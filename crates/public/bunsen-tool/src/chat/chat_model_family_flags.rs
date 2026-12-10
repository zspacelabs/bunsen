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
        resources::ResourceCache,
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
    ChatBackend,
    ChatModel,
    GemmaChat,
    LlamaChat,
    NanoChatChat,
    OlmoChat,
    Qwen3_5Chat,
    Qwen3Chat,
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

/// A loaded chat, of whichever kit its checkpoint is.
pub enum LoadedChat {
    Qwen3(Arc<ChatModel<Qwen3Chat>>),
    Qwen3_5(Arc<ChatModel<Qwen3_5Chat>>),
    Gemma(Arc<ChatModel<GemmaChat>>),
    Llama(Arc<ChatModel<LlamaChat>>),
    NanoChat(Arc<ChatModel<NanoChatChat>>),
    Olmo(Arc<ChatModel<OlmoChat>>),
}

/// An operation over a loaded chat, whatever its kit:
/// [`LoadedChat::visit`] hands it the typed model.
pub trait ChatVisitor {
    /// What the operation gives.
    type Output;

    /// Runs the operation over `chat`.
    fn visit<B: ChatBackend>(
        self,
        chat: &Arc<ChatModel<B>>,
    ) -> Self::Output;
}

impl LoadedChat {
    /// Runs `visitor` over the typed model: the one place a loaded chat's
    /// kit is matched.
    pub fn visit<V: ChatVisitor>(
        &self,
        visitor: V,
    ) -> V::Output {
        match self {
            LoadedChat::Qwen3(chat) => visitor.visit(chat),
            LoadedChat::Qwen3_5(chat) => visitor.visit(chat),
            LoadedChat::Gemma(chat) => visitor.visit(chat),
            LoadedChat::Llama(chat) => visitor.visit(chat),
            LoadedChat::NanoChat(chat) => visitor.visit(chat),
            LoadedChat::Olmo(chat) => visitor.visit(chat),
        }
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

    /// What an `hf:org/repo` checkpoint of the family can be, for a
    /// listing; `None` when the family takes none.
    pub fn hf_note(self) -> Option<&'static str> {
        match self {
            ChatModelFamily::Qwen3 => {
                Some("hf:org/repo: any Hugging Face repo in transformers' Qwen3ForCausalLM layout")
            }
            ChatModelFamily::Qwen3_5 => Some(
                "hf:org/repo (under `family qwen3.5`): any Hugging Face repo in a \
                 transformers Qwen3.5's layout",
            ),
            ChatModelFamily::Gemma => Some(
                "hf:org/repo (under `family gemma`): any Hugging Face repo in a \
                 transformers Gemma's layout",
            ),
            ChatModelFamily::Llama => Some(
                "hf:org/repo (under `family llama`): any Hugging Face repo in \
                 transformers' LlamaForCausalLM layout",
            ),
            ChatModelFamily::NanoChat => None,
            ChatModelFamily::Olmo => Some(
                "hf:org/repo (under `family olmo`): any Hugging Face repo in \
                 transformers' OlmoeForCausalLM layout",
            ),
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
        fn rows_of<H: ConstructInit>(
            factory: &BuildFactory<H>
        ) -> BunsenResult<Vec<(String, ResolvedBuild)>> {
            factory
                .ids()
                .into_iter()
                .map(|id| Ok((id.clone(), factory.lookup(&id)?.1)))
                .collect()
        }
        match self {
            ChatModelFamily::Qwen3 => rows_of(&default_qwen3_factory()?),
            ChatModelFamily::Qwen3_5 => rows_of(&default_qwen3_5_factory()?),
            ChatModelFamily::Gemma => rows_of(&default_gemma_factory()?),
            ChatModelFamily::Llama => rows_of(&default_llama_factory()?),
            ChatModelFamily::NanoChat => rows_of(&default_nanochat_factory()?),
            ChatModelFamily::Olmo => rows_of(&default_olmoe_factory()?),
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
    ) -> BunsenResult<(LoadedChat, BuildSummary)> {
        Ok(match self {
            ChatModelFamily::Qwen3 => {
                let factory = default_qwen3_factory()?;
                require_template(&factory, name)?;
                let loaded = factory.load(name, cache, device, policy)?;
                let chat = ChatModel::from_construct(loaded.handle)?;
                (LoadedChat::Qwen3(Arc::new(chat)), loaded.summary)
            }
            ChatModelFamily::Qwen3_5 => {
                let factory = default_qwen3_5_factory()?;
                require_template(&factory, name)?;
                let loaded = factory.load(name, cache, device, policy)?;
                let chat = ChatModel::new(Qwen3_5Chat::from_construct(loaded.handle)?);
                (LoadedChat::Qwen3_5(Arc::new(chat)), loaded.summary)
            }
            ChatModelFamily::Gemma => {
                let factory = default_gemma_factory()?;
                require_template(&factory, name)?;
                let loaded = factory.load(name, cache, device, policy)?;
                let chat = ChatModel::new(GemmaChat::from_construct(loaded.handle)?);
                (LoadedChat::Gemma(Arc::new(chat)), loaded.summary)
            }
            ChatModelFamily::Llama => {
                let factory = default_llama_factory()?;
                require_template(&factory, name)?;
                let loaded = factory.load(name, cache, device, policy)?;
                let chat = ChatModel::new(LlamaChat::from_construct(loaded.handle)?);
                (LoadedChat::Llama(Arc::new(chat)), loaded.summary)
            }
            ChatModelFamily::NanoChat => {
                let loaded = default_nanochat_factory()?.load(name, cache, device, policy)?;
                let chat = ChatModel::new(NanoChatChat::from_construct(loaded.handle)?);
                (LoadedChat::NanoChat(Arc::new(chat)), loaded.summary)
            }
            ChatModelFamily::Olmo => {
                let factory = default_olmoe_factory()?;
                require_template(&factory, name)?;
                let loaded = factory.load(name, cache, device, policy)?;
                let chat = ChatModel::new(OlmoChat::from_construct(loaded.handle)?);
                (LoadedChat::Olmo(Arc::new(chat)), loaded.summary)
            }
        })
    }

    /// Brings every file of `name` into `cache`, and prints where each one
    /// is.
    pub fn fetch(
        self,
        name: &str,
        cache: &ResourceCache,
    ) -> BunsenResult<()> {
        let (id, loaded) = match self {
            ChatModelFamily::Qwen3 => {
                let model = default_qwen3_factory()?.resolve(name, cache)?;
                let map = model.plan(cache)?;
                (model.id(), cache.load(&map)?)
            }
            ChatModelFamily::Qwen3_5 => {
                let model = default_qwen3_5_factory()?.resolve(name, cache)?;
                let map = model.plan(cache)?;
                (model.id(), cache.load(&map)?)
            }
            ChatModelFamily::Gemma => {
                let model = default_gemma_factory()?.resolve(name, cache)?;
                let map = model.plan(cache)?;
                (model.id(), cache.load(&map)?)
            }
            ChatModelFamily::Llama => {
                let model = default_llama_factory()?.resolve(name, cache)?;
                let map = model.plan(cache)?;
                (model.id(), cache.load(&map)?)
            }
            ChatModelFamily::NanoChat => {
                let model = default_nanochat_factory()?.resolve(name, cache)?;
                let map = model.plan(cache)?;
                (model.id(), cache.load(&map)?)
            }
            ChatModelFamily::Olmo => {
                let model = default_olmoe_factory()?.resolve(name, cache)?;
                let map = model.plan(cache)?;
                (model.id(), cache.load(&map)?)
            }
        };
        println!("{id}:");
        for (key, part) in loaded.iter() {
            println!("  {key}: {}", part.path.display());
        }
        Ok(())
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
