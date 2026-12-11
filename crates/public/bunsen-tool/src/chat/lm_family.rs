//! [`LmFamily`]: the language model families chat and generate run.

use std::sync::Arc;

use bunsen::{
    data::{
        builds::{
            BuildProvider,
            BuildSummary,
            CATALOG,
            CONFIG,
            KitFactory,
            LookupExpr,
            kit_named,
        },
        catalog::ResolvedBuild,
        formats::LoadPolicy,
        resources::{
            LoadedResourceSet,
            ResourceCache,
        },
    },
    errors::{
        BunsenError,
        BunsenResult,
        sys_at,
    },
    kits::{
        language::generation::{
            driver::DynCachedLm,
            gemma::pretrained::{
                DEFAULT_GEMMA_MODEL,
                GEMMA_KIT,
            },
            llama::pretrained::{
                DEFAULT_LLAMA_MODEL,
                LLAMA_KIT,
            },
            nanochat::pretrained::{
                DEFAULT_NANOCHAT_MODEL,
                NANOCHAT_KIT,
            },
            olmo::pretrained::{
                DEFAULT_OLMOE_MODEL,
                OLMO_KIT,
            },
            pretrained::{
                LmKitFactory,
                lm_kit_factories,
                lm_kit_for_architectures,
            },
            qwen3::pretrained::{
                DEFAULT_QWEN3_MODEL,
                QWEN3_KIT,
            },
            qwen3_5::pretrained::{
                DEFAULT_QWEN3_5_MODEL,
                QWEN3_5_KIT,
            },
        },
        support::{
            construct::LmPolicy,
            model_config::resolve_presets,
        },
    },
};
use bunsen_app::device::DeviceSession;

use crate::chat::{
    ChatModel,
    ChatParts,
    LmChat,
    nanochat_chat_parts,
    no_chat_template,
    template_chat_parts,
};

/// A language model family: one kit of bunsen's table, or the `OLMo` kit's
/// two entries (Olmicro's base models and `OLMoE`). Chat runs every family;
/// generate, those that continue text ([`generates`](Self::generates)).
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum LmFamily {
    /// Qwen's Qwen3.
    Qwen3,

    /// Qwen's Qwen3.5.
    #[value(name = "qwen3.5")]
    Qwen3_5,

    /// Google's Gemma.
    Gemma,

    /// Meta's Llama.
    Llama,

    /// Andrej Karpathy's nanochat.
    #[value(name = "nanochat")]
    NanoChat,

    /// Ai2's `OLMo` family: the Olmicro base models and the `OLMoE` mixtures
    /// of experts. Chat takes the rows with a chat template.
    Olmo,
}

impl LmFamily {
    /// Every family, in the order a listing shows them and a name is looked
    /// up in them.
    pub const ALL: [LmFamily; 6] = [
        LmFamily::Qwen3,
        LmFamily::Qwen3_5,
        LmFamily::Gemma,
        LmFamily::Llama,
        LmFamily::NanoChat,
        LmFamily::Olmo,
    ];

    /// The family whose name is `name`.
    pub fn from_name(name: &str) -> Option<LmFamily> {
        Self::ALL.into_iter().find(|f| f.name() == name)
    }

    /// The family's name, as `--family` takes it.
    pub fn name(self) -> &'static str {
        match self {
            LmFamily::Qwen3 => "qwen3",
            LmFamily::Qwen3_5 => "qwen3.5",
            LmFamily::Gemma => "gemma",
            LmFamily::Llama => "llama",
            LmFamily::NanoChat => "nanochat",
            LmFamily::Olmo => "olmo",
        }
    }

    /// The family's kit, as its table entries name it.
    pub fn kit(self) -> &'static str {
        match self {
            LmFamily::Qwen3 => QWEN3_KIT,
            LmFamily::Qwen3_5 => QWEN3_5_KIT,
            LmFamily::Gemma => GEMMA_KIT,
            LmFamily::Llama => LLAMA_KIT,
            LmFamily::NanoChat => NANOCHAT_KIT,
            LmFamily::Olmo => OLMO_KIT,
        }
    }

    /// The checkpoint chat runs when `--model` is not given: a chat model.
    pub fn default_model(self) -> &'static str {
        match self {
            LmFamily::Qwen3 => DEFAULT_QWEN3_MODEL,
            LmFamily::Qwen3_5 => DEFAULT_QWEN3_5_MODEL,
            LmFamily::Gemma => DEFAULT_GEMMA_MODEL,
            LmFamily::Llama => DEFAULT_LLAMA_MODEL,
            LmFamily::NanoChat => DEFAULT_NANOCHAT_MODEL,
            LmFamily::Olmo => DEFAULT_OLMOE_MODEL,
        }
    }

    /// Whether `generate` continues text with the family's checkpoints:
    /// every family's but nanochat's, whose checkpoints are chat models.
    pub fn generates(self) -> bool {
        self != LmFamily::NanoChat
    }

    /// The family's entries in the table ([`lm_kit_factories`]).
    ///
    /// # Errors
    /// When a kit's factory doesn't build.
    pub fn kits(self) -> BunsenResult<Vec<Box<dyn LmKitFactory>>> {
        Ok(lm_kit_factories()?
            .into_iter()
            .filter(|kit| kit.kit() == self.kit())
            .collect())
    }

    /// The family's providers, in search order, each once.
    ///
    /// # Errors
    /// As [`kits`](Self::kits).
    pub fn providers(self) -> BunsenResult<Vec<Arc<dyn BuildProvider>>> {
        let mut providers: Vec<Arc<dyn BuildProvider>> = Vec::new();
        for kit in self.kits()? {
            for provider in kit.providers() {
                if !providers.iter().any(|p| p.name() == provider.name()) {
                    providers.push(provider);
                }
            }
        }
        Ok(providers)
    }

    /// The family's checkpoints by name: each entry's rows, by id.
    ///
    /// # Errors
    /// As [`kits`](Self::kits) and each entry's rows.
    pub fn rows(self) -> BunsenResult<Vec<(String, ResolvedBuild)>> {
        let mut rows = Vec::new();
        for kit in self.kits()? {
            rows.extend(kit.rows()?);
        }
        Ok(rows)
    }

    /// The family of `name`, a ref no build describes (`hf:org/repo`): the
    /// one whose kit builds the repo's `config.json` `architectures`, read
    /// from the repo (fetched into `cache`).
    ///
    /// # Errors
    /// [`Policy`](bunsen::errors::BunsenErrorKind::Policy) naming `--family`
    /// when the repo states no architecture a kit builds; as fetching and
    /// reading its `config.json`.
    pub fn of_ref(
        name: &str,
        cache: &ResourceCache,
    ) -> BunsenResult<LmFamily> {
        let kits = lm_kit_factories()?;
        let architectures = ref_architectures(&kits, name, cache)?;
        let kit = lm_kit_for_architectures(&kits, &architectures).ok_or_else(|| {
            BunsenError::policy(format!(
                "{name}: its config.json names {architectures:?}, which no language kit builds; \
                 name the family (`--family <family>`)"
            ))
        })?;
        Self::ALL
            .into_iter()
            .find(|f| f.kit() == kit.kit())
            .ok_or_else(|| BunsenError::internal(format!("no family of kit {}", kit.kit())))
    }

    /// The entry among the family's `kits` that loads `name`: the one whose
    /// catalog names it; for a ref, when the family has more than one, the
    /// one that builds the repo's architecture; else the first.
    ///
    /// # Errors
    /// As reading a ref's `config.json`.
    fn entry_for<'k>(
        kits: &'k [Box<dyn LmKitFactory>],
        name: &str,
        cache: &ResourceCache,
    ) -> BunsenResult<&'k dyn LmKitFactory> {
        if let Some(kit) = kit_named(kits, name) {
            return Ok(kit);
        }
        if kits.len() > 1 {
            let architectures = ref_architectures(kits, name, cache)?;
            if let Some(kit) = lm_kit_for_architectures(kits, &architectures) {
                return Ok(kit);
            }
        }
        Ok(kits
            .first()
            .ok_or_else(|| BunsenError::internal("a family without a kit"))?
            .as_ref())
    }

    /// Loads `name` on `device` under `policy`, through `cache`, as any
    /// kit's model; with the build that answered it.
    ///
    /// # Errors
    /// As the entry's [`load`](LmKitFactory::load).
    pub fn load(
        self,
        name: &str,
        cache: &ResourceCache,
        device: &DeviceSession,
        policy: LoadPolicy,
    ) -> BunsenResult<(Arc<dyn DynCachedLm>, BuildSummary)> {
        let kits = self.kits()?;
        Self::entry_for(&kits, name, cache)?.load(name, cache, device, policy)
    }

    /// Loads `name` as a chat: refuses a built-in checkpoint with no chat
    /// template before anything of it is fetched ([`require_template`]),
    /// loads it, and reads its [`chat_parts`](Self::chat_parts).
    ///
    /// # Errors
    /// As [`require_template`], [`load`](Self::load) and the parts.
    pub fn chat(
        self,
        name: &str,
        cache: &ResourceCache,
        device: &DeviceSession,
        policy: LoadPolicy,
    ) -> BunsenResult<(Arc<ChatModel>, BuildSummary)> {
        let kits = self.kits()?;
        let kit = Self::entry_for(&kits, name, cache)?;
        if self != LmFamily::NanoChat {
            require_template(kit, name)?;
        }
        let (model, summary) = kit.load(name, cache, device, policy)?;
        let parts = self.chat_parts(model.as_ref())?;
        Ok((
            Arc::new(ChatModel::new(LmChat::new(model, parts)?)),
            summary,
        ))
    }

    /// What a chat reads `model`'s conversation and replies through:
    /// nanochat's layout, or a `transformers` checkpoint's template.
    ///
    /// # Errors
    /// As [`nanochat_chat_parts`] and [`template_chat_parts`].
    pub fn chat_parts(
        self,
        model: &dyn DynCachedLm,
    ) -> BunsenResult<ChatParts> {
        match self {
            LmFamily::NanoChat => nanochat_chat_parts(model),
            _ => template_chat_parts(model),
        }
    }

    /// Brings every file of `name` into `cache`: the build's id, and what
    /// the cache holds for it.
    ///
    /// # Errors
    /// As the entry's [`fetch`](KitFactory::fetch).
    pub fn fetch(
        self,
        name: &str,
        cache: &ResourceCache,
    ) -> BunsenResult<(String, LoadedResourceSet)> {
        let kits = self.kits()?;
        Self::entry_for(&kits, name, cache)?.fetch(name, cache)
    }
}

/// Refuses a built-in checkpoint none of whose presets names a chat
/// template, before anything of it is fetched. An `hf:` repo's template is
/// found in its files, so it is checked when it loads.
///
/// # Errors
/// As the lookup and resolving the row's presets;
/// [`InvalidResource`](bunsen::errors::BunsenErrorKind::InvalidResource)
/// for a row with no template.
pub fn require_template(
    kit: &dyn KitFactory,
    name: &str,
) -> BunsenResult<()> {
    let expr = LookupExpr::parse(name)?;
    // A provider's ref (`hf:org/repo`) answers only through a cache: its
    // template is in its files, checked when it loads.
    if expr
        .name
        .split_once(':')
        .is_some_and(|(provider, _)| provider != CATALOG)
    {
        return Ok(());
    }
    let (provider, build) = kit.lookup(name)?;
    if provider != CATALOG {
        return Ok(());
    }
    let selection = expr.selection;
    let resolved = resolve_presets(&LmPolicy::default(), &build.presets, &selection)?;
    match resolved.config.generation.chat_template {
        Some(_) => Ok(()),
        None => Err(no_chat_template(name)),
    }
}

/// The `architectures` of the repo `name` names, from its `config.json`,
/// fetched into `cache` through the first of `kits` that reads
/// `transformers` repos.
fn ref_architectures(
    kits: &[Box<dyn LmKitFactory>],
    name: &str,
    cache: &ResourceCache,
) -> BunsenResult<Vec<String>> {
    let kit = kits
        .iter()
        .find(|kit| !kit.architectures().is_empty())
        .ok_or_else(|| BunsenError::policy(format!("{name}: no kit reads a repo")))?;
    let set = kit.resolve(name, cache)?.to_resource_set().family(CONFIG);
    let loaded = cache.load(&set)?;
    let path = &loaded
        .get(CONFIG)
        .ok_or_else(|| BunsenError::invalid_resource(format!("{name}: no config.json")))?
        .path;
    let text = std::fs::read_to_string(path).map_err(sys_at("read", path))?;
    let config: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| BunsenError::invalid_resource(format!("{}: {e}", path.display())))?;
    Ok(config["architectures"]
        .as_array()
        .map(|names| {
            names
                .iter()
                .filter_map(|n| n.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use bunsen::kits::language::generation::{
        gemma::pretrained::default_gemma_factory,
        llama::pretrained::default_llama_factory,
        olmo::pretrained::{
            default_olmicro_factory,
            default_olmoe_factory,
        },
        qwen3::pretrained::default_qwen3_factory,
        qwen3_5::pretrained::default_qwen3_5_factory,
    };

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
        // A hub ref is left to its load, whose files hold its template.
        require_template(&qwen3, "hf:Qwen/Qwen3-0.6B").unwrap();
        // Olmicro's rows are base models: none chats.
        let olmicro = default_olmicro_factory().unwrap();
        for id in olmicro.ids() {
            assert!(require_template(&olmicro, &id).is_err(), "{id}");
        }
        let err =
            require_template(&gemma, "gemma-2b{generation: {chat_template: null}}").unwrap_err();
        assert!(err.to_string().contains("no chat template"), "{err}");
    }
}
