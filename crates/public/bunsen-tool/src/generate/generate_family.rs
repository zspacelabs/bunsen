//! The kits whose checkpoints continue text.

use std::sync::Arc;

use bunsen::{
    errors::BunsenResult,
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

/// The checkpoints `generate` chooses among: the builds of every family
/// that continues text ([`LmFamily::generates`]), the defaults
/// [`GENERATE_DEFAULTS`], and `default`, Olmicro's 275M.
///
/// # Errors
/// As [`LmFamily::rows`].
pub fn generate_menu() -> BunsenResult<ModelMenu> {
    let mut builds = Vec::new();
    for family in LmFamily::ALL.into_iter().filter(|f| f.generates()) {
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
    /// default; a row, and a revision of it, choose their family.
    #[test]
    fn test_the_menu_and_the_families() {
        let menu = generate_menu().unwrap();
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
            assert_eq!(
                LmFamily::of_choice(None, &choice).unwrap(),
                Some(family),
                "{name}"
            );
        }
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
