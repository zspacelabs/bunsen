//! How the chat commands choose a checkpoint, on the catalog pipeline.
use bunsen::{
    data::catalog::CatalogName,
    errors::BunsenResult,
};
use bunsen_app::catalog::SelectionFlags;

use crate::{
    chat::ChatModelFamily,
    support::{
        ModelChoice,
        ModelFit,
        ModelMenu,
    },
};

/// The chat commands' defaults: a tuned model (`keep: instruct`, labeled
/// `instruct`), and each release group's newest weighted first (`release:
/// latest`, labeled `latest`).
pub const CHAT_DEFAULTS: &str =
    "[{keep: instruct, as: instruct}, {weigh: {by: [{release: latest}]}, as: latest}]";

impl ChatModelFamily {
    /// The family whose command name is `name`.
    pub fn from_name(name: &str) -> Option<ChatModelFamily> {
        ChatModelFamily::ALL.into_iter().find(|f| f.name() == name)
    }

    /// The family's listed checkpoints, by their full names in the
    /// built-in catalog: what the chat commands choose among.
    ///
    /// # Errors
    /// As [`rows`](Self::rows).
    pub fn builds(self) -> BunsenResult<Vec<CatalogName>> {
        Ok(self.rows()?.into_iter().map(|(_, row)| row.name).collect())
    }
}

/// The chat commands' menu, within `family` or across every family: its
/// builds, [`CHAT_DEFAULTS`], and `default`, the family's default checkpoint
/// ([`ChatModelFamily::default_model`]), or across families Qwen3's.
///
/// # Errors
/// As [`ChatModelFamily::rows`].
pub fn chat_menu(family: Option<ChatModelFamily>) -> BunsenResult<ModelMenu> {
    let families: Vec<ChatModelFamily> = match family {
        Some(family) => vec![family],
        None => ChatModelFamily::ALL.to_vec(),
    };
    let mut builds = Vec::new();
    for family in families {
        builds.extend(family.rows()?.into_iter().map(|(_, row)| row));
    }
    let command = match family {
        Some(family) => format!("chat family {}", family.name()),
        None => "chat".to_string(),
    };
    let default = family.unwrap_or(ChatModelFamily::Qwen3).default_model();
    Ok(ModelMenu::new(command, CHAT_DEFAULTS, default, builds))
}

/// The checkpoint `names` (each `--model`) and `flags` (the selection and
/// preset flags) choose from [`chat_menu`], held to `fit`
/// ([`ModelMenu::with_fit`]), as [`ModelMenu::choose`], and its family: a
/// ref (`hf:org/repo`) is of `family`, or across families Qwen3's, as no
/// build describes it.
///
/// # Errors
/// As [`ModelMenu::choose`] and [`chat_menu`].
pub fn choose_checkpoint(
    family: Option<ChatModelFamily>,
    names: &[String],
    flags: &SelectionFlags,
    fit: Option<ModelFit>,
) -> BunsenResult<(ChatModelFamily, String)> {
    let choice = chat_menu(family)?.with_fit(fit).choose(names, flags)?;
    match &choice {
        ModelChoice::Ref(name) => Ok((family.unwrap_or(ChatModelFamily::Qwen3), name.clone())),
        ModelChoice::Build(name, _) => {
            for family in ChatModelFamily::ALL {
                if family.builds()?.contains(name) {
                    return Ok((family, choice.spec()));
                }
            }
            unreachable!("the choice is one of the menu's builds")
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;
    use crate::support::ChooseArgs;

    /// A stand-in for a chat command's selection flags.
    #[derive(clap::Parser, Debug)]
    struct Flags {
        #[command(flatten)]
        choose: ChooseArgs,
    }

    fn choose_with(
        family: Option<ChatModelFamily>,
        argv: &[&str],
    ) -> BunsenResult<(ChatModelFamily, String)> {
        choose_fitting(family, argv, None)
    }

    /// [`choose_with`], held to `fit`.
    fn choose_fitting(
        family: Option<ChatModelFamily>,
        argv: &[&str],
        fit: Option<ModelFit>,
    ) -> BunsenResult<(ChatModelFamily, String)> {
        let Flags { choose } = Flags::try_parse_from([&["flags"], argv].concat()).unwrap();
        choose_checkpoint(family, &choose.model, &choose.flags(&[])?, fit)
    }

    /// On a 24 GB device that loads bf16 widened to f32 (wgpu), the largest
    /// Qwen3 that fits three quarters of it is the 4B (16.1 GB on it), not
    /// the 8B (32.8 GB) or the 30B-A3B (122 GB); a build chosen past the
    /// bound (`--unset fits`), or named alone, that does not fit is refused.
    #[test]
    fn test_choices_fit_the_device() {
        let card = Some(ModelFit {
            device_bytes: 24_000_000_000,
            widens_half: true,
        });
        let largest = [
            "--model",
            "qwen/qwen3",
            "--select",
            "{order: {desc: parameters}}",
        ];
        let pick = |argv: &[&str], fit| choose_fitting(None, argv, fit).unwrap().1;
        let refused = |argv: &[&str], fit| {
            let error = choose_fitting(None, argv, fit).unwrap_err().to_string();
            assert!(error.contains("--ignore-fit"), "{error}");
            error
        };
        assert_eq!(
            pick(&largest, None),
            "qwen/qwen3/qwen3-coder-480b-a35b-instruct"
        );
        assert_eq!(pick(&largest, card), "qwen/qwen3/qwen3-4b");
        // Chosen past the bound, or named alone, a build too large is refused.
        let error = refused(&[&largest[..], &["--unset", "fits"]].concat(), card);
        assert!(
            error.contains("qwen3-coder-480b-a35b-instruct takes 1920.6 GB"),
            "{error}"
        );
        refused(&["--model", "qwen3-8b"], card);
        // A device that keeps bf16 (cuda) fits the 8B's 16.4 GB.
        let cuda = card.map(|fit| ModelFit {
            widens_half: false,
            ..fit
        });
        assert_eq!(pick(&largest, cuda), "qwen/qwen3/qwen3-8b");
        assert_eq!(pick(&["--model", "qwen3-8b"], cuda), "qwen/qwen3/qwen3-8b");
    }

    /// `--model list` holds to the device as a choice does: on a 24 GB card
    /// that widens bf16, the thinking Qwen3s it lists are the 4B alone, the
    /// 30B-A3B left out by `fits`.
    #[test]
    fn test_list_fits_the_device() {
        let card = Some(ModelFit {
            device_bytes: 24_000_000_000,
            widens_half: true,
        });
        let Flags { choose } =
            Flags::try_parse_from(["flags", "--select", "{keep: {thinking: {eq: always}}}"])
                .unwrap();
        let flags = choose.flags(&[]).unwrap();
        let list = |fit| chat_menu(None).unwrap().with_fit(fit).list(&flags).unwrap();
        let kept = |text: &str| -> Vec<String> {
            text.split("# left out")
                .next()
                .unwrap()
                .lines()
                .filter(|l| l.starts_with("qwen/"))
                .map(|l| l.split_whitespace().next().unwrap().to_string())
                .collect()
        };
        let all = list(None);
        assert_eq!(
            kept(&all),
            [
                "qwen/qwen3/qwen3-30b-a3b-thinking-2507",
                "qwen/qwen3/qwen3-4b-thinking-2507"
            ],
            "{all}"
        );
        let fitting = list(card);
        assert_eq!(
            kept(&fitting),
            ["qwen/qwen3/qwen3-4b-thinking-2507"],
            "{fitting}"
        );
        assert!(
            fitting.contains("qwen3-30b-a3b-thinking-2507: fails"),
            "{fitting}"
        );
    }

    /// On a device too small for every build, the choice's error names the
    /// `fits` stage, the budget, and `--ignore-fit`.
    #[test]
    fn test_nothing_fits_says_so() {
        let tiny = ModelFit {
            device_bytes: 100_000_000,
            widens_half: true,
        };
        let flags = Flags::try_parse_from(["flags"])
            .unwrap()
            .choose
            .flags(&[])
            .unwrap();
        let error = chat_menu(None)
            .unwrap()
            .with_fit(Some(tiny))
            .choose(&[], &flags)
            .unwrap_err()
            .to_string();
        for part in [
            "no build is left",
            "as `fits`",
            "within 0.0 GB",
            "--ignore-fit",
        ] {
            assert!(error.contains(part), "{part}: {error}");
        }
    }

    fn choose(
        family: Option<ChatModelFamily>,
        argv: &[&str],
    ) -> (ChatModelFamily, String) {
        choose_with(family, argv).unwrap()
    }

    /// Every family's default is its own default checkpoint; across
    /// families, Qwen3's.
    #[test]
    fn test_defaults() {
        for family in ChatModelFamily::ALL {
            assert_eq!(
                choose(Some(family), &[]),
                (family, family.default_model().to_string())
            );
        }
        assert_eq!(
            choose(None, &[]),
            (
                ChatModelFamily::Qwen3,
                ChatModelFamily::Qwen3.default_model().to_string()
            )
        );
    }

    /// Every listed checkpoint, named by its full name or its bare name, is
    /// itself, of its family, across families and within its own.
    #[test]
    fn test_every_row_is_its_own() {
        for family in ChatModelFamily::ALL {
            for (_, row) in family.rows().unwrap() {
                let full = row.name.to_string();
                for name in [full.as_str(), row.name.leaf()] {
                    assert_eq!(
                        choose(None, &["--model", name]),
                        (family, full.clone()),
                        "{name}"
                    );
                    assert_eq!(
                        choose(Some(family), &["--model", name]),
                        (family, full.clone()),
                        "{name}"
                    );
                }
                for alias in &row.aliases {
                    let alias = alias.leaf();
                    assert_eq!(choose(None, &["--model", alias]).0, family, "{alias}");
                }
            }
        }
        assert_eq!(
            choose(None, &["--model", "catalog:gemma/gemma/gemma-2-2b-it"]).0,
            ChatModelFamily::Gemma
        );
    }

    /// An `hf:` repo is its ref, of the family the command is in, else
    /// Qwen3's, and takes no `--select`.
    #[test]
    fn test_hub_repos_pass_through() {
        assert_eq!(
            choose(None, &["--model", "hf:Qwen/Qwen3-0.6B"]),
            (ChatModelFamily::Qwen3, "hf:Qwen/Qwen3-0.6B".to_string())
        );
        assert_eq!(
            choose(
                Some(ChatModelFamily::Gemma),
                &["--model", "hf:unsloth/gemma-3-1b-it"]
            ),
            (
                ChatModelFamily::Gemma,
                "hf:unsloth/gemma-3-1b-it".to_string()
            )
        );
        assert!(
            choose_with(
                None,
                &["--model", "hf:Qwen/Qwen3-0.6B", "--select", "{limit: 1}"]
            )
            .is_err()
        );
    }

    /// A group is a set the defaults choose within; `--select` narrows it
    /// further, and `--unset` drops a default.
    #[test]
    fn test_selections() {
        let (family, name) = choose(None, &["--model", "gemma"]);
        assert_eq!(family, ChatModelFamily::Gemma);
        assert!(name.ends_with("-it"), "{name}: a tuned model");
        let (family, _) = choose(None, &["--model", "nanochat-students"]);
        assert_eq!(family, ChatModelFamily::NanoChat);
        // Of the Qwen3s that always think, a 24 GB wgpu card holds the 4B; with
        // no device to fit, the 30B-A3B (61 GB) is as good a choice.
        let always = [
            "--model",
            "qwen3",
            "--select",
            "{keep: {thinking: {eq: always}}}",
        ];
        let card = Some(ModelFit {
            device_bytes: 24_000_000_000,
            widens_half: true,
        });
        let (_, name) = choose_fitting(None, &always, card).unwrap();
        assert_eq!(name, "qwen/qwen3/qwen3-4b-thinking-2507");
        let (_, name) = choose(None, &always);
        assert_eq!(name, "qwen/qwen3/qwen3-30b-a3b-thinking-2507");
        let (_, name) = choose(
            None,
            &[
                "--model",
                "qwen/qwen3",
                "--select",
                "[{keep: {instruct: false}}, {order: parameters}]",
                "--unset",
                "instruct",
            ],
        );
        assert_eq!(name, "qwen/qwen3/qwen3-0.6b-base");
        assert!(choose_with(None, &["--model", "no-such-model"]).is_err());
    }

    /// The presets keep only the builds that offer them, wherever the flag
    /// is written: `--on thinking` across families leaves the families
    /// that think, and within one that doesn't, nothing.
    #[test]
    fn test_presets_narrow() {
        for argv in [
            &["--on", "thinking", "--model", "qwen"][..],
            &["--model", "qwen", "--on", "thinking"][..],
        ] {
            let (family, _) = choose(None, argv);
            assert!(
                matches!(family, ChatModelFamily::Qwen3 | ChatModelFamily::Qwen3_5),
                "{argv:?}"
            );
        }
        let (family, name) = choose(Some(ChatModelFamily::Qwen3_5), &["--off", "thinking"]);
        assert_eq!(family, ChatModelFamily::Qwen3_5);
        assert_eq!(name, ChatModelFamily::Qwen3_5.default_model());
        assert!(choose_with(Some(ChatModelFamily::NanoChat), &["--on", "thinking"]).is_err());
    }

    /// `--model list` ranks the menu: every build, the defaults' left-outs
    /// with why, and a `--select` narrowing it.
    #[test]
    fn test_list() {
        let menu = chat_menu(None).unwrap();
        let all = menu.list(&SelectionFlags::default()).unwrap();
        let total = menu.builds.len();
        assert!(all.starts_with("# chat: "), "{all}");
        assert!(all.contains(&format!(" of {total} builds")), "{all}");
        assert!(
            all.contains(&format!(
                "{} (default)",
                ChatModelFamily::Qwen3.default_model()
            )),
            "{all}"
        );
        assert!(all.contains("# left out: "), "{all}");
        assert!(all.contains("(by defaults)"), "{all}");
        let Flags { choose } =
            Flags::try_parse_from(["flags", "--select", "{from: gemma}", "--unset", "instruct"])
                .unwrap();
        let gemma = menu.list(&choose.flags(&[]).unwrap()).unwrap();
        let kept = gemma.lines().next().unwrap();
        let count = ChatModelFamily::Gemma.builds().unwrap().len();
        assert!(kept.contains(&format!(": {count} of {total}")), "{gemma}");
        let one = chat_menu(Some(ChatModelFamily::Gemma)).unwrap();
        assert!(
            one.list(&SelectionFlags::default())
                .unwrap()
                .starts_with("# chat family gemma: ")
        );
    }
}
