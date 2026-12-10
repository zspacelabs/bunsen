//! The kits whose checkpoints continue text.

use std::sync::Arc;

use bunsen::{
    blocks::transformers::models::language_decoder::LmDecoderModel,
    burner::device::DeviceSession,
    data::{
        builds::{
            BuildFactory,
            BuildSummary,
            ConstructInit,
        },
        catalog::ResolvedBuild,
        formats::LoadPolicy,
        resources::ResourceCache,
    },
    errors::BunsenResult,
    kits::{
        language::generation::{
            gemma::pretrained::default_gemma_factory,
            llama::pretrained::default_llama_factory,
            olmo::pretrained::{
                DEFAULT_OLMICRO_MODEL,
                default_olmicro_factory,
                default_olmoe_factory,
            },
            qwen3::pretrained::default_qwen3_factory,
            qwen3_5::pretrained::default_qwen3_5_factory,
        },
        support::{
            construct::LmConstruct,
            tokens::BunsenTokenizer,
        },
    },
};

use crate::{
    chat::{
        ChatModel,
        ChatParts,
        LmChat,
    },
    generate::PlainText,
    support::ModelMenu,
};

/// The selection stages every choice but a build named alone goes through:
/// none, so `--model` and `--select` alone choose.
pub const GENERATE_DEFAULTS: &str = "[]";

/// A kit whose checkpoints continue text: each a
/// [`LmDecoderModel`](bunsen::blocks::transformers::models::language_decoder::LmDecoderModel)
/// built by its factory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenerateFamily {
    /// Ai2's `OLMo` family: the Olmicro base models and their training
    /// checkpoints, and the `OLMoE` mixtures of experts, through the kit's
    /// two factories (Olmicro's first, which takes `hf:org/repo`).
    Olmo,

    /// Meta's Llama.
    Llama,

    /// Qwen's Qwen3.
    Qwen3,

    /// Qwen's dense Qwen3.5.
    Qwen3_5,

    /// Google's Gemma.
    Gemma,
}

impl GenerateFamily {
    /// Every family, in the order a name is looked up in them.
    pub const ALL: [GenerateFamily; 5] = [
        GenerateFamily::Olmo,
        GenerateFamily::Llama,
        GenerateFamily::Qwen3,
        GenerateFamily::Qwen3_5,
        GenerateFamily::Gemma,
    ];

    /// The family's name.
    pub fn name(self) -> &'static str {
        match self {
            GenerateFamily::Olmo => "olmo",
            GenerateFamily::Llama => "llama",
            GenerateFamily::Qwen3 => "qwen3",
            GenerateFamily::Qwen3_5 => "qwen3.5",
            GenerateFamily::Gemma => "gemma",
        }
    }

    /// The family's checkpoints by name: each row, by its id.
    ///
    /// # Errors
    /// As the family's factory.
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
            GenerateFamily::Olmo => {
                let mut rows = rows_of(&default_olmicro_factory()?)?;
                rows.extend(rows_of(&default_olmoe_factory()?)?);
                Ok(rows)
            }
            GenerateFamily::Llama => rows_of(&default_llama_factory()?),
            GenerateFamily::Qwen3 => rows_of(&default_qwen3_factory()?),
            GenerateFamily::Qwen3_5 => rows_of(&default_qwen3_5_factory()?),
            GenerateFamily::Gemma => rows_of(&default_gemma_factory()?),
        }
    }

    /// The family whose factory knows `name` (a row, an alias, a row's
    /// revision, `hf:org/repo` for the first, Olmo); `None` when none does.
    ///
    /// # Errors
    /// As the families' factories.
    pub fn of(name: &str) -> BunsenResult<Option<GenerateFamily>> {
        for family in Self::ALL {
            let found = match family {
                GenerateFamily::Olmo => {
                    default_olmicro_factory()?.lookup(name).is_ok()
                        || default_olmoe_factory()?.lookup(name).is_ok()
                }
                GenerateFamily::Llama => default_llama_factory()?.lookup(name).is_ok(),
                GenerateFamily::Qwen3 => default_qwen3_factory()?.lookup(name).is_ok(),
                GenerateFamily::Qwen3_5 => default_qwen3_5_factory()?.lookup(name).is_ok(),
                GenerateFamily::Gemma => default_gemma_factory()?.lookup(name).is_ok(),
            };
            if found {
                return Ok(Some(family));
            }
        }
        Ok(None)
    }

    /// Loads `name` on `device` under `policy`, through `cache`; with the
    /// build that answered it.
    ///
    /// # Errors
    /// As the family's factory.
    pub fn load(
        self,
        name: &str,
        cache: &ResourceCache,
        device: &DeviceSession,
        policy: LoadPolicy,
    ) -> BunsenResult<(Arc<LmConstruct<LmDecoderModel>>, BuildSummary)> {
        let loaded = match self {
            GenerateFamily::Olmo => {
                let olmicro = default_olmicro_factory()?;
                if olmicro.lookup(name).is_ok() {
                    olmicro.load(name, cache, device, policy)?
                } else {
                    default_olmoe_factory()?.load(name, cache, device, policy)?
                }
            }
            GenerateFamily::Llama => default_llama_factory()?.load(name, cache, device, policy)?,
            GenerateFamily::Qwen3 => default_qwen3_factory()?.load(name, cache, device, policy)?,
            GenerateFamily::Qwen3_5 => {
                default_qwen3_5_factory()?.load(name, cache, device, policy)?
            }
            GenerateFamily::Gemma => default_gemma_factory()?.load(name, cache, device, policy)?,
        };
        Ok((loaded.handle, loaded.summary))
    }
}

/// The checkpoints `generate` chooses among: every family's builds, the
/// defaults [`GENERATE_DEFAULTS`], and `default`, `OLMo`'s default.
///
/// # Errors
/// As [`GenerateFamily::rows`].
pub fn generate_menu() -> BunsenResult<ModelMenu> {
    let mut builds = Vec::new();
    for family in GenerateFamily::ALL {
        builds.extend(family.rows()?.into_iter().map(|(_, row)| row));
    }
    Ok(ModelMenu::new(
        "generate",
        GENERATE_DEFAULTS,
        DEFAULT_OLMICRO_MODEL,
        builds,
    ))
}

/// A loaded checkpoint as a chat model that continues text: its tokenizer
/// files' [`BunsenTokenizer`], [`PlainText`] in place of a chat template,
/// and its generation policy (its stop tokens and sampling).
///
/// # Errors
/// [`InvalidResource`](bunsen::errors::BunsenErrorKind::InvalidResource)
/// for a checkpoint without its tokenizer files or a stop token; as the
/// tokenizer.
pub fn text_model(
    bundle: Arc<LmConstruct<LmDecoderModel>>
) -> BunsenResult<Arc<ChatModel<LmChat<LmDecoderModel>>>> {
    let missing = |what: &str| {
        bunsen::errors::BunsenError::invalid_resource(format!("a checkpoint without {what}"))
    };
    let tokenizer = BunsenTokenizer::from_files(
        bundle
            .tokenizer()
            .ok_or_else(|| missing("tokenizer.json"))?,
        bundle.tokenizer_config(),
    )?;
    let parts = ChatParts {
        tokenizer: Arc::new(tokenizer),
        renderer: Arc::new(PlainText),
        generation: bundle.policy.generation.clone(),
    };
    Ok(Arc::new(ChatModel::new(LmChat::new(bundle, parts)?)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The menu holds every family's rows, `OLMo`'s 275M its default; a row and
    /// a revision of it are `OLMo`'s, another kit's row its own.
    #[test]
    fn test_the_menu_and_the_families() {
        let menu = generate_menu().unwrap();
        assert_eq!(menu.default, DEFAULT_OLMICRO_MODEL);
        for family in GenerateFamily::ALL {
            let rows = family.rows().unwrap();
            assert!(!rows.is_empty(), "{}", family.name());
            for (_, row) in rows {
                assert!(menu.builds.iter().any(|b| b.name == row.name));
            }
        }
        for (name, family) in [
            ("olmicro-275m-base", GenerateFamily::Olmo),
            ("olmicro-275m-base@stage1-step0161186", GenerateFamily::Olmo),
            ("olmoe-1b-7b-0924", GenerateFamily::Olmo),
            ("olmoe-1b-7b-0924@step10000-tokens41B", GenerateFamily::Olmo),
            ("llama-2-7b", GenerateFamily::Llama),
            ("qwen3-0.6b", GenerateFamily::Qwen3),
        ] {
            assert_eq!(GenerateFamily::of(name).unwrap(), Some(family), "{name}");
        }
        assert_eq!(GenerateFamily::of("no-such-model").unwrap(), None);
    }

    /// `--model row@revision` chooses the row at that revision, one its table
    /// names; alone.
    #[test]
    fn test_a_revision_is_chosen() {
        use crate::support::ChooseArgs;

        let menu = generate_menu().unwrap();
        let flags = ChooseArgs::default().flags(&[]).unwrap();
        let choose = |names: &[&str]| {
            let names: Vec<String> = names.iter().map(|n| n.to_string()).collect();
            menu.choose(&names, &flags).map(|c| c.spec())
        };
        assert_eq!(
            choose(&["olmicro-275m-base@stage1-step0161186"]).unwrap(),
            "allenai/olmicro/olmicro-275m-base@stage1-step0161186"
        );
        assert_eq!(
            choose(&["olmoe-1b-7b-0924@step10000-tokens41B"]).unwrap(),
            "allenai/olmoe/olmoe-1b-7b-0924@step10000-tokens41B",
            "a sharded row's revision"
        );
        assert_eq!(choose(&[]).unwrap(), DEFAULT_OLMICRO_MODEL);
        let err = choose(&["olmicro-275m-base@no-such-step"]).unwrap_err();
        assert!(
            err.to_string().contains("no revision `no-such-step`"),
            "{err}"
        );
        let err = choose(&["olmicro-275m-base@stage1-step0161186", "llama-2-7b"]).unwrap_err();
        assert!(err.to_string().contains("alone"), "{err}");
    }
}
