//! How `decide` chooses a checkpoint: [`LanguageDecideTask`].
use bunsen::{
    data::builds::KitFactory,
    errors::BunsenResult,
    kits::language::decision::laya::pretrained::{
        DEFAULT_LAYA_MODEL,
        LAYA_KIT,
        default_laya_factory,
    },
};
use bunsen_app::choose::ModelExample;

use crate::support::ModelTask;

/// `language decide`: Laya's checkpoints, the newest release first.
#[derive(Debug)]
pub struct LanguageDecideTask;

impl ModelTask for LanguageDecideTask {
    type Family = ();

    const COMMAND: &'static str = "language decide";
    /// Each release group's newest weighted first, labeled `latest`.
    const DEFAULTS: &'static str = "[{weigh: {by: [{release: latest}]}, as: latest}]";
    const EXAMPLES: &'static [ModelExample] = &[
        ModelExample {
            model: "laya",
            what: "the newest Laya",
        },
        ModelExample {
            model: "laya-multilingual",
            what: "Laya, multilingual",
        },
    ];

    fn families() -> BunsenResult<Vec<()>> {
        Ok(vec![()])
    }

    fn family_name((): ()) -> &'static str {
        LAYA_KIT
    }

    fn kits((): ()) -> BunsenResult<Vec<Box<dyn KitFactory>>> {
        Ok(vec![Box::new(default_laya_factory()?)])
    }

    fn default_model(_: Option<()>) -> BunsenResult<String> {
        Ok(DEFAULT_LAYA_MODEL.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::testing::choose_args;

    fn choose_with(argv: &[&str]) -> BunsenResult<String> {
        let choose = choose_args(argv);
        Ok(LanguageDecideTask::choose(None, &choose.model, &choose.flags(&[])?, None)?.spec())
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
