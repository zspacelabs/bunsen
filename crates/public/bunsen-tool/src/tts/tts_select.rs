//! How `tts` chooses a checkpoint, on the catalog pipeline.
use bunsen::{
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::speech::tts::zonos3::pretrained::DEFAULT_ZONOS3_MODEL,
};
use bunsen_app::catalog::SelectionFlags;

use crate::{
    support::{
        ModelChoice,
        ModelFit,
        ModelMenu,
    },
    tts::{
        TtsFamily,
        tts_builds,
    },
};

/// `tts`'s defaults: each release group's newest weighted first, labeled
/// `latest`.
pub const TTS_DEFAULTS: &str = "[{weigh: {by: [{release: latest}]}, as: latest}]";

/// `tts`'s menu: every family's listed builds, or `family`'s alone,
/// [`TTS_DEFAULTS`], and `default`, `family`'s default checkpoint, or,
/// without one, [`DEFAULT_ZONOS3_MODEL`].
///
/// # Errors
/// As [`TtsFamily::rows`].
pub fn tts_menu(family: Option<TtsFamily>) -> BunsenResult<ModelMenu> {
    let mut builds = Vec::new();
    for f in TtsFamily::ALL {
        if family.is_none_or(|family| family == f) {
            builds.extend(f.rows()?.into_iter().map(|(_, row)| row));
        }
    }
    let default = family.map_or(DEFAULT_ZONOS3_MODEL, TtsFamily::default_model);
    Ok(ModelMenu::new("tts", TTS_DEFAULTS, default, builds))
}

/// The TTS checkpoint `names` (each `--model`) and `flags` (the selection
/// and preset flags) choose from [`tts_menu`], held to `fit`
/// ([`ModelMenu::with_fit`]), as [`ModelMenu::choose`], and its family
/// ([`TtsFamily::of_choice`]).
///
/// # Errors
/// As [`ModelMenu::choose`], [`tts_menu`] and [`TtsFamily::of_choice`].
pub fn choose_tts_model(
    names: &[String],
    flags: &SelectionFlags,
    family: Option<TtsFamily>,
    fit: Option<ModelFit>,
) -> BunsenResult<(String, TtsFamily)> {
    let choice = tts_menu(family)?.with_fit(fit).choose(names, flags)?;
    Ok((choice.spec(), TtsFamily::of_choice(family, &choice)?))
}

impl TtsFamily {
    /// The family of `choice`, made from `family`'s menu (every family's
    /// without): its build's, or for a ref (`hf:org/repo`), which no build
    /// describes, `family`, which it needs.
    ///
    /// # Errors
    /// [`Policy`](bunsen::errors::BunsenErrorKind::Policy) for a ref without a
    /// family; as [`tts_builds`].
    pub fn of_choice(
        family: Option<TtsFamily>,
        choice: &ModelChoice,
    ) -> BunsenResult<TtsFamily> {
        match choice {
            ModelChoice::Ref(name) => family.ok_or_else(|| {
                BunsenError::policy(format!(
                    "`{name}` names no family: pass --family (zonos3 or qwen3-tts)"
                ))
            }),
            ModelChoice::Build(name, _) => Ok(tts_builds()?
                .into_iter()
                .find(|(n, _)| n == name)
                .map(|(_, f)| f)
                .expect("the choice is one of the menu's builds")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::testing::choose_args;

    fn choose(argv: &[&str]) -> (String, TtsFamily) {
        choose_in(argv, None)
    }

    fn choose_in(
        argv: &[&str],
        family: Option<TtsFamily>,
    ) -> (String, TtsFamily) {
        let choose = choose_args(argv);
        choose_tts_model(&choose.model, &choose.flags(&[]).unwrap(), family, None).unwrap()
    }

    /// The default is ZONOS3's, or the family's; every listed checkpoint of
    /// every family, by its name, is itself, of its family; a ref takes the
    /// family it is given, and needs one.
    #[test]
    fn test_choose() {
        assert_eq!(
            choose(&[]),
            (DEFAULT_ZONOS3_MODEL.to_string(), TtsFamily::Zonos3)
        );
        for family in TtsFamily::ALL {
            assert_eq!(
                choose_in(&[], Some(family)),
                (family.default_model().to_string(), family)
            );
            for (_, row) in family.rows().unwrap() {
                let name = row.name.to_string();
                assert_eq!(choose(&["--model", &name]), (name.clone(), family));
            }
        }
        assert_eq!(choose(&["--model", "zonos3-mini"]).0, DEFAULT_ZONOS3_MODEL);
        assert_eq!(
            choose(&["--model", "qwen3-tts"]).1,
            TtsFamily::Qwen3Tts,
            "a family's name chooses among its builds"
        );
        assert_eq!(
            choose_in(&["--model", "hf:org/repo"], Some(TtsFamily::Qwen3Tts)),
            ("hf:org/repo".to_string(), TtsFamily::Qwen3Tts)
        );
        let flags = SelectionFlags::default();
        let error = choose_tts_model(&["hf:org/repo".to_string()], &flags, None, None).unwrap_err();
        assert_eq!(error.kind(), bunsen::errors::BunsenErrorKind::Policy);
    }
}
