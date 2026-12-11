//! The kits whose checkpoints continue text.

use std::sync::Arc;

use bunsen::{
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::{
        language::generation::{
            driver::DynCachedLm,
            olmo::pretrained::DEFAULT_OLMICRO_MODEL,
        },
        support::{
            construct::{
                TOKENIZER,
                TOKENIZER_CONFIG,
            },
            tokens::BunsenTokenizer,
        },
    },
};

use crate::{
    chat::{
        ChatModel,
        ChatParts,
        LmChat,
        LmFamily,
    },
    generate::PlainText,
    support::ModelMenu,
};

/// The selection stages every choice but a build named alone goes through:
/// none, so `--model` and `--select` alone choose.
pub const GENERATE_DEFAULTS: &str = "[]";

/// The checkpoints `language generate` chooses among: `family`'s builds, or
/// those of every family that continues text ([`LmFamily::generates`]); the
/// defaults [`GENERATE_DEFAULTS`]; and `default`, `family`'s, or Olmicro's
/// 275M.
///
/// # Errors
/// As [`generating_families`] and [`LmFamily::rows`].
pub fn generate_menu(family: Option<LmFamily>) -> BunsenResult<ModelMenu<LmFamily>> {
    let mut builds = Vec::new();
    for family in generating_families(family)? {
        builds.extend(family.rows()?.into_iter().map(|(_, row)| (row, family)));
    }
    let (command, default) = match family {
        Some(family) => (
            format!("language generate --family {}", family.name()),
            generate_default(family),
        ),
        None => ("language generate".to_string(), DEFAULT_OLMICRO_MODEL),
    };
    Ok(ModelMenu::new(command, GENERATE_DEFAULTS, default, builds))
}

/// The checkpoint `language generate` continues text with in `family` when
/// nothing is named: `OLMo`'s is Olmicro's 275M, a base model (its chat
/// default is `OLMoE`'s instruct model); every other family's, its default.
pub fn generate_default(family: LmFamily) -> &'static str {
    match family {
        LmFamily::Olmo => DEFAULT_OLMICRO_MODEL,
        family => family.default_model(),
    }
}

/// `family`, or every family that continues text
/// ([`LmFamily::generates`]).
///
/// # Errors
/// [`Policy`](bunsen::errors::BunsenErrorKind::Policy) for a `family` that
/// does not continue text (nanochat).
pub fn generating_families(family: Option<LmFamily>) -> BunsenResult<Vec<LmFamily>> {
    match family {
        Some(family) if !family.generates() => Err(BunsenError::policy(format!(
            "--family {}: its checkpoints chat, and do not continue text",
            family.name()
        ))),
        Some(family) => Ok(vec![family]),
        None => Ok(LmFamily::ALL
            .into_iter()
            .filter(|f| f.generates())
            .collect()),
    }
}

/// A loaded checkpoint as a chat model that continues text: its tokenizer
/// files' [`BunsenTokenizer`], [`PlainText`] in place of a chat template,
/// and its generation policy (its stop tokens and sampling).
///
/// # Errors
/// [`InvalidResource`](bunsen::errors::BunsenErrorKind::InvalidResource)
/// for a checkpoint without its tokenizer files or a stop token; as the
/// tokenizer.
pub fn text_model(model: Arc<dyn DynCachedLm>) -> BunsenResult<Arc<ChatModel>> {
    let missing = |what: &str| {
        bunsen::errors::BunsenError::invalid_resource(format!("a checkpoint without {what}"))
    };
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
    Ok(Arc::new(ChatModel::new(LmChat::new(model, parts)?)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The menu holds every family's rows but nanochat's, `OLMo`'s 275M its
    /// default; a row, and a revision of it, choose their family. A family's
    /// menu is its rows, its default its own; nanochat has none.
    #[test]
    fn test_the_menu_and_the_families() {
        let menu = generate_menu(None).unwrap();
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
            ("qwen3-0.6b", LmFamily::Qwen3),
        ] {
            let choice = menu.choose(&[name.to_string()], &flags).unwrap();
            assert_eq!(LmFamily::of_choice(None, &choice), Some(family), "{name}");
        }
        let llama = generate_menu(Some(LmFamily::Llama)).unwrap();
        assert_eq!(llama.default, LmFamily::Llama.default_model());
        let olmo = generate_menu(Some(LmFamily::Olmo)).unwrap();
        assert_eq!(olmo.default, DEFAULT_OLMICRO_MODEL);
        assert_eq!(llama.builds.len(), LmFamily::Llama.rows().unwrap().len());
        assert!(generate_menu(Some(LmFamily::NanoChat)).is_err());
    }

    /// `--model row@revision` chooses the row at that revision, one its table
    /// names; alone.
    #[test]
    fn test_a_revision_is_chosen() {
        use crate::support::ChooseArgs;

        let menu = generate_menu(None).unwrap();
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
