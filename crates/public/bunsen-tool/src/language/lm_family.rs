//! [`LmFamily`]: the language model families chat and generate run.

use std::sync::Arc;

use bunsen::{
    data::{
        builds::{
            BuildSummary,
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
    },
    kits::{
        language::generation::{
            driver::DynCachedLm,
            pretrained::{
                LmFamilySpec,
                LmKitFactory,
                lm_families,
                lm_kit_factories,
            },
        },
        support::{
            construct::LmPolicy,
            model_config::resolve_presets,
        },
    },
};
use bunsen_app::device::DeviceSession;

use crate::language::chat::{
    ChatModel,
    ChatParts,
    LmChat,
    nanochat_chat_parts,
    no_chat_template,
    template_chat_parts,
};

/// A language model family, as `--family` names it: one of bunsen's
/// [`lm_families`] ([`spec`](Self::spec)), a set of the catalog's family
/// groups, its checkpoints loaded by whichever kits of bunsen's table build
/// them ([`kits`](Self::kits)). Chat runs every family; generate, those that
/// continue text ([`generates`](Self::generates)).
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum LmFamily {
    /// Qwen's Qwen3.
    Qwen3,

    /// Qwen's Qwen3.5.
    #[value(name = "qwen3_5")]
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

    /// Meta's Llama 3.2 Vision, text only.
    ///
    /// Its checkpoints chat (the Instruct model) and continue text with no
    /// image: nothing here gives them one.
    Mllama,
}

impl LmFamily {
    /// Every family, in the order a listing shows them and a name is looked
    /// up in them.
    pub const ALL: [LmFamily; 7] = [
        LmFamily::Qwen3,
        LmFamily::Qwen3_5,
        LmFamily::Gemma,
        LmFamily::Llama,
        LmFamily::NanoChat,
        LmFamily::Olmo,
        LmFamily::Mllama,
    ];

    /// The family whose name is `name`.
    pub fn from_name(name: &str) -> Option<LmFamily> {
        Self::ALL.into_iter().find(|f| f.name() == name)
    }

    /// The family's name, as `--family` takes it.
    pub fn name(self) -> &'static str {
        match self {
            LmFamily::Qwen3 => "qwen3",
            LmFamily::Qwen3_5 => "qwen3_5",
            LmFamily::Gemma => "gemma",
            LmFamily::Llama => "llama",
            LmFamily::NanoChat => "nanochat",
            LmFamily::Olmo => "olmo",
            LmFamily::Mllama => "mllama",
        }
    }

    /// The family's entry in bunsen's [`lm_families`]: its family groups and
    /// its defaults.
    ///
    /// # Panics
    /// When the table has no family of [`name`](Self::name): a bunsen-tool
    /// bug, which its tests rule out.
    pub fn spec(self) -> &'static LmFamilySpec {
        lm_families()
            .iter()
            .find(|spec| spec.name == self.name())
            .unwrap_or_else(|| panic!("no language model family `{}`", self.name()))
    }

    /// The checkpoint chat runs when `--model` is not given: a chat model.
    pub fn default_model(self) -> &'static str {
        self.spec().chat_default
    }

    /// The checkpoint generate runs when `--model` is not given; `None` for
    /// a family that does not continue text.
    pub fn generate_default(self) -> Option<&'static str> {
        self.spec().generate_default
    }

    /// Whether `generate` continues text with the family's checkpoints:
    /// every family's but nanochat's, whose checkpoints are chat models.
    pub fn generates(self) -> bool {
        self.spec().generates()
    }

    /// The entries of bunsen's table ([`lm_kit_factories`]) that serve the
    /// family: each that lists a row the family selects.
    ///
    /// # Errors
    /// When a kit's factory or its rows don't build.
    pub fn kits(self) -> BunsenResult<Vec<Box<dyn LmKitFactory>>> {
        let spec = self.spec();
        let mut kits = Vec::new();
        for kit in lm_kit_factories()? {
            if kit.rows()?.iter().any(|(_, row)| spec.selects(row)) {
                kits.push(kit);
            }
        }
        Ok(kits)
    }

    /// The family's checkpoints by name: the rows of its
    /// [`kits`](Self::kits) it selects, by id.
    ///
    /// # Errors
    /// As [`kits`](Self::kits) and each entry's rows.
    pub fn rows(self) -> BunsenResult<Vec<(String, ResolvedBuild)>> {
        let spec = self.spec();
        let mut rows = Vec::new();
        for kit in self.kits()? {
            rows.extend(kit.rows()?.into_iter().filter(|(_, row)| spec.selects(row)));
        }
        Ok(rows)
    }

    /// The entry among the family's `kits` that loads `name`: the one whose
    /// catalog names it; else the first, whose factory then says what it is
    /// missing.
    ///
    /// # Errors
    /// [`Invariant`](bunsen::errors::BunsenErrorCategory::Invariant) for a family
    /// without a kit.
    fn entry_for<'k>(
        kits: &'k [Box<dyn LmKitFactory>],
        name: &str,
    ) -> BunsenResult<&'k dyn LmKitFactory> {
        if let Some(kit) = kit_named(kits, name) {
            return Ok(kit);
        }
        Ok(kits
            .first()
            .ok_or_else(|| BunsenError::invariant("a family without a kit"))?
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
        Self::entry_for(&kits, name)?.load(name, cache, device, policy)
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
        let kit = Self::entry_for(&kits, name)?;
        if self != LmFamily::NanoChat {
            require_template(kit, name)?;
        }
        let (model, summary) = kit.load(name, cache, device, policy)?;
        let parts = self.chat_parts(model.as_ref())?;
        Ok((
            Arc::new(ChatModel::new(LmChat::try_new(model, parts)?)),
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
        Self::entry_for(&kits, name)?.fetch(name, cache)
    }
}

/// Refuses a checkpoint none of whose presets names a chat template, before
/// anything of it is fetched.
///
/// # Errors
/// As the lookup and resolving the row's presets;
/// [`Malformed`](bunsen::errors::BunsenErrorCategory::Malformed)
/// for a row with no template.
pub fn require_template(
    kit: &dyn KitFactory,
    name: &str,
) -> BunsenResult<()> {
    let expr = LookupExpr::parse(name)?;
    let (_, build) = kit.lookup(name)?;
    let resolved = resolve_presets(&LmPolicy::default(), &build.presets, &expr.selection)?;
    match resolved.config.generation.chat_template {
        Some(_) => Ok(()),
        None => Err(no_chat_template(name)),
    }
}

#[cfg(test)]
mod tests {
    use bunsen::kits::language::generation::{
        attention_lm::pretrained::{
            DEFAULT_OLMOE_MODEL,
            default_llama_factory,
            default_olmoe_factory,
            default_qwen3_factory,
        },
        gemma::pretrained::default_gemma_factory,
        hybrid_lm::pretrained::{
            default_olmicro_factory,
            default_qwen3_5_factory,
        },
        mllama::pretrained::{
            DEFAULT_MLLAMA_MODEL,
            default_mllama_factory,
        },
    };

    use super::*;

    /// Every built-in chat checkpoint has a chat template, a pretrained
    /// Gemma its family's; a pretrained Llama, Llama 3.2 Vision or `OLMoE`
    /// has none, and is refused, as is a lookup whose patch takes a template
    /// away, before anything is fetched.
    #[test]
    fn test_require_template() {
        let gemma = default_gemma_factory();
        for id in gemma.ids() {
            require_template(&gemma, &id).unwrap_or_else(|e| panic!("{id}: {e}"));
        }
        let qwen3 = default_qwen3_factory();
        for id in qwen3.ids() {
            require_template(&qwen3, &id).unwrap_or_else(|e| panic!("{id}: {e}"));
        }
        let qwen3_5 = default_qwen3_5_factory();
        for id in qwen3_5.ids() {
            require_template(&qwen3_5, &id).unwrap_or_else(|e| panic!("{id}: {e}"));
        }
        let llama = default_llama_factory();
        for id in llama.ids() {
            // The chat, instruct and guard rows; not the pretrained models.
            let tuned = ["-chat", "-instruct", "guard-"]
                .iter()
                .any(|t| id.contains(t));
            assert_eq!(require_template(&llama, &id).is_ok(), tuned, "{id}");
        }
        let olmoe = default_olmoe_factory();
        for id in olmoe.ids() {
            // The SFT, DPO and Instruct rows; not the base models.
            let tuned = ["-sft", "-dpo", "-instruct"].iter().any(|t| id.contains(t));
            assert_eq!(require_template(&olmoe, &id).is_ok(), tuned, "{id}");
        }
        assert!(require_template(&olmoe, DEFAULT_OLMOE_MODEL).is_ok());
        // Olmicro's rows are base models: none chats.
        let olmicro = default_olmicro_factory();
        for id in olmicro.ids() {
            assert!(require_template(&olmicro, &id).is_err(), "{id}");
        }
        // Llama 3.2 Vision: the Instruct model chats; its pretrained model
        // does not.
        let mllama = default_mllama_factory();
        for id in mllama.ids() {
            let tuned = id.ends_with("-instruct");
            assert_eq!(require_template(&mllama, &id).is_ok(), tuned, "{id}");
        }
        assert!(require_template(&mllama, DEFAULT_MLLAMA_MODEL).is_ok());
        let err =
            require_template(&gemma, "gemma-2b{generation: {chat_template: null}}").unwrap_err();
        assert!(err.to_string().contains("no chat template"), "{err}");
    }

    /// The families are bunsen's [`lm_families`], in order; the families'
    /// kits are the table's entries, each one family's, and a family's rows
    /// are its kits' rows.
    #[test]
    fn test_the_families_are_the_tables() {
        let names: Vec<&str> = LmFamily::ALL.iter().map(|f| f.spec().name).collect();
        let table: Vec<&str> = lm_families().iter().map(|f| f.name).collect();
        assert_eq!(names, table);
        for family in LmFamily::ALL {
            assert_eq!(LmFamily::from_name(family.name()), Some(family));
        }
        let mut served = Vec::new();
        for family in LmFamily::ALL {
            let kits = family.kits().unwrap();
            assert!(!kits.is_empty(), "{}", family.name());
            let mut kit_rows = Vec::new();
            for kit in &kits {
                served.push(kit.default_model());
                kit_rows.extend(kit.rows().unwrap().into_iter().map(|(id, _)| id));
            }
            let rows: Vec<String> = family
                .rows()
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            assert_eq!(rows, kit_rows, "{}", family.name());
        }
        let entries: Vec<&str> = lm_kit_factories()
            .unwrap()
            .iter()
            .map(|kit| kit.default_model())
            .collect();
        assert_eq!(served, entries);
    }
}
