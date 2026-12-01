//! How `decide` chooses a checkpoint, on the catalog pipeline.
use bunsen::{
    errors::BunsenResult,
    kits::language::decision::laya::pretrained::{
        DEFAULT_LAYA_MODEL,
        default_laya_factory,
    },
};
use bunsen_app::catalog::SelectionFlags;

use crate::support::{
    ModelChoice,
    ModelFit,
    ModelMenu,
};

/// `decide`'s defaults: each release group's newest weighted first,
/// labeled `latest`.
pub const DECIDE_DEFAULTS: &str = "[{weigh: {by: [{release: latest}]}, as: latest}]";

/// `decide`'s menu: Laya's listed builds, [`DECIDE_DEFAULTS`], and
/// `default`, [`DEFAULT_LAYA_MODEL`].
///
/// # Errors
/// As the Laya factory's.
pub fn decide_menu() -> BunsenResult<ModelMenu> {
    let builds = default_laya_factory()?
        .list()
        .into_iter()
        .map(|(_, row)| row)
        .collect();
    Ok(ModelMenu::new(
        "decide",
        DECIDE_DEFAULTS,
        DEFAULT_LAYA_MODEL,
        builds,
    ))
}

/// The Laya checkpoint `names` (each `--model`) and `flags` (the selection
/// and preset flags) choose from [`decide_menu`], held to `fit`
/// ([`ModelMenu::with_fit`]), as [`ModelMenu::choose`]: a ref
/// (`hf:org/repo`) is itself.
///
/// # Errors
/// As [`ModelMenu::choose`] and [`decide_menu`].
pub fn choose_decide_model(
    names: &[String],
    flags: &SelectionFlags,
    fit: Option<ModelFit>,
) -> BunsenResult<String> {
    Ok(match decide_menu()?.with_fit(fit).choose(names, flags)? {
        ModelChoice::Ref(name) => name,
        ModelChoice::Build(name) => name.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;
    use crate::support::ChooseArgs;

    /// A stand-in for `decide run`'s selection flags.
    #[derive(clap::Parser, Debug)]
    struct Flags {
        #[command(flatten)]
        choose: ChooseArgs,
    }

    fn choose_with(argv: &[&str]) -> BunsenResult<String> {
        let Flags { choose } = Flags::try_parse_from([&["flags"], argv].concat()).unwrap();
        choose_decide_model(&choose.model, &choose.flags(&[])?, None)
    }

    fn choose(argv: &[&str]) -> String {
        choose_with(argv).unwrap()
    }

    /// The default is Laya's default; every listed checkpoint, by its name,
    /// is itself; `--select` chooses by tags.
    #[test]
    fn test_choose() {
        assert_eq!(choose(&[]), DEFAULT_LAYA_MODEL);
        for (_, row) in default_laya_factory().unwrap().list() {
            assert_eq!(
                choose(&["--model", &row.name.to_string()]),
                row.name.to_string()
            );
        }
        assert_eq!(
            choose(&["--model", "laya", "--select", "{order: parameters}"]),
            "laya/laya/laya-multilingual",
            "the smaller model first"
        );
        assert_eq!(choose(&["--model", "hf:org/repo"]), "hf:org/repo");
        assert!(
            choose_with(&[
                "--model",
                "laya",
                "--select",
                "{keep: {language: {has: zz-Zzzz}}}"
            ])
            .is_err()
        );
    }
}
