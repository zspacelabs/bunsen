//! The language model families whose checkpoints continue text.

use std::sync::Arc;

use bunsen::{
    data::{
        builds::KitFactory,
        catalog::ResolvedBuild,
    },
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenResult,
    },
    kits::{
        language::generation::driver::DynCachedLm,
        support::{
            construct::{
                TOKENIZER,
                TOKENIZER_CONFIG,
            },
            tokens::BunsenTokenizer,
        },
    },
};
use bunsen_app::choose::ModelExample;
use clap::{
    ValueEnum,
    builder::PossibleValue,
};

use crate::{
    language::{
        LmFamily,
        chat::{
            ChatModel,
            ChatParts,
            LanguageChatTask,
            LmChat,
        },
        generate::PlainText,
    },
    support::ModelTask,
};

/// `language generate`: the checkpoints of every family that continues text
/// ([`LmFamily::generates`]).
#[derive(Debug)]
pub struct LanguageGenerateTask;

impl ModelTask for LanguageGenerateTask {
    type Family = LmFamily;

    const COMMAND: &'static str = "language generate";
    /// None, so `--model` and `--select` alone choose.
    const DEFAULTS: &'static str = "[]";
    const EXAMPLES: &'static [ModelExample] = &[
        ModelExample {
            model: "olmicro",
            what: "an Olmicro base model",
        },
        ModelExample {
            model: "olmicro-275m-base@stage1-step0001000",
            what: "Olmicro 275M at an early training checkpoint",
        },
        ModelExample {
            model: "qwen3-4b-base",
            what: "Qwen3 4B's base model",
        },
    ];

    /// Every family, nanochat's too, so `--family nanochat` is refused by
    /// [`check_family`](Self::check_family), saying why.
    fn families() -> BunsenResult<Vec<LmFamily>> {
        Ok(LmFamily::ALL.to_vec())
    }

    fn family_name(family: LmFamily) -> &'static str {
        family.name()
    }

    fn family_value(family: LmFamily) -> PossibleValue {
        family.to_possible_value().expect("every family is a value")
    }

    fn kits(family: LmFamily) -> BunsenResult<Vec<Box<dyn KitFactory>>> {
        LanguageChatTask::kits(family)
    }

    fn rows(family: LmFamily) -> BunsenResult<Vec<(String, ResolvedBuild)>> {
        LanguageChatTask::rows(family)
    }

    /// The family's [`generate_default`](LmFamily::generate_default):
    /// `OLMo`'s is Olmicro's 275M, a base model (its chat default is
    /// `OLMoE`'s instruct model); across families, `OLMo`'s.
    ///
    /// # Errors
    /// As [`check_family`](Self::check_family), for a family that does not
    /// continue text.
    fn default_model(family: Option<LmFamily>) -> BunsenResult<String> {
        let family = family.unwrap_or(LmFamily::Olmo);
        Self::check_family(family)?;
        family
            .generate_default()
            .map(str::to_string)
            .ok_or_else(|| BunsenError::invariant("a family that continues text has no default"))
    }

    /// Refuses a family that does not continue text (nanochat).
    fn check_family(family: LmFamily) -> BunsenResult<()> {
        if family.generates() {
            Ok(())
        } else {
            Err(BunsenError::constraint(format!(
                "--family {}: its checkpoints chat, and do not continue text",
                family.name()
            ))
            .with_blame(BunsenBlame::User))
        }
    }
}

/// A loaded checkpoint as a chat model that continues text: its tokenizer
/// files' [`BunsenTokenizer`], [`PlainText`] in place of a chat template,
/// and its generation policy (its stop tokens and sampling).
///
/// # Errors
/// [`Malformed`](bunsen::errors::BunsenErrorCategory::Malformed)
/// for a checkpoint without its tokenizer files or a stop token; as the
/// tokenizer.
pub fn text_model(model: Arc<dyn DynCachedLm>) -> BunsenResult<Arc<ChatModel>> {
    let missing =
        |what: &str| bunsen::errors::BunsenError::malformed(format!("a checkpoint without {what}"));
    let tokenizer = BunsenTokenizer::from_files(
        model
            .file(TOKENIZER)
            .ok_or_else(|| missing("tokenizer.json"))?,
        model.file(TOKENIZER_CONFIG),
    )?;
    let parts = ChatParts {
        tokenizer: Arc::new(tokenizer),
        renderer: Arc::new(PlainText),
        generation: model.policy().generation.clone(),
    };
    Ok(Arc::new(ChatModel::new(LmChat::try_new(model, parts)?)))
}

#[cfg(test)]
mod tests {
    use bunsen::{
        errors::BunsenErrorCategory,
        kits::language::generation::{
            hybrid_lm::pretrained::DEFAULT_OLMICRO_MODEL,
            mllama::pretrained::DEFAULT_MLLAMA_MODEL,
        },
    };

    use super::*;

    /// The menu holds every family's rows but nanochat's, `OLMo`'s 275M its
    /// default; a row, and a revision of it, choose their family. A family's
    /// menu is its rows, its default its own (Llama 3.2 Vision's, its
    /// Instruct model); nanochat has none.
    #[test]
    fn test_the_menu_and_the_families() {
        let menu = LanguageGenerateTask::menu(None).unwrap();
        assert_eq!(menu.default, DEFAULT_OLMICRO_MODEL);
        for family in LmFamily::ALL.into_iter().filter(|f| f.generates()) {
            let rows = family.rows().unwrap();
            assert!(!rows.is_empty(), "{}", family.name());
            for (_, row) in rows {
                assert!(menu.builds.iter().any(|b| b.name == row.name));
            }
        }
        let flags = crate::support::ChooseArgs::default().flags(&[]).unwrap();
        for (name, family) in [
            ("olmicro-275m-base", LmFamily::Olmo),
            ("olmicro-275m-base@stage1-step0161186", LmFamily::Olmo),
            ("olmoe-1b-7b-0924", LmFamily::Olmo),
            ("olmoe-1b-7b-0924@step10000-tokens41B", LmFamily::Olmo),
            ("llama-2-7b", LmFamily::Llama),
            ("llama-3.2-11b-vision", LmFamily::Mllama),
            ("qwen3-0.6b", LmFamily::Qwen3),
        ] {
            let choice = menu.choose(&[name.to_string()], &flags).unwrap();
            assert_eq!(choice.kind, family, "{name}");
        }
        let llama = LanguageGenerateTask::menu(Some(LmFamily::Llama)).unwrap();
        assert_eq!(llama.default, LmFamily::Llama.default_model());
        let olmo = LanguageGenerateTask::menu(Some(LmFamily::Olmo)).unwrap();
        assert_eq!(olmo.default, DEFAULT_OLMICRO_MODEL);
        assert_eq!(llama.builds.len(), LmFamily::Llama.rows().unwrap().len());
        // Llama 3.2 Vision continues text with its Instruct model, no image.
        let mllama = LanguageGenerateTask::menu(Some(LmFamily::Mllama)).unwrap();
        assert_eq!(mllama.default, DEFAULT_MLLAMA_MODEL);
        assert_eq!(mllama.builds.len(), 2);
        assert!(LanguageGenerateTask::menu(Some(LmFamily::NanoChat)).is_err());
    }

    /// `--model row@revision` chooses the row at that revision, one its table
    /// names; alone.
    #[test]
    fn test_a_revision_is_chosen() {
        use crate::support::ChooseArgs;

        let menu = LanguageGenerateTask::menu(None).unwrap();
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
        assert_eq!(err.category(), BunsenErrorCategory::Absent);
        assert!(
            err.to_string()
                .contains("no revision of `allenai/olmicro/olmicro-275m-base` \"no-such-step\""),
            "{err}"
        );
        let err = choose(&["olmicro-275m-base@stage1-step0161186", "llama-2-7b"]).unwrap_err();
        assert!(err.to_string().contains("alone"), "{err}");
    }
}
