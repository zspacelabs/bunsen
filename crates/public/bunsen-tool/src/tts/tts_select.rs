//! How `tts` chooses a checkpoint, on the catalog pipeline.
use bunsen::{
    errors::BunsenResult,
    kits::speech::tts::zonos3::pretrained::DEFAULT_ZONOS3_MODEL,
};
use bunsen_app::catalog::SelectionFlags;

use crate::{
    support::{
        ModelFit,
        ModelMenu,
    },
    tts::TtsFamily,
};

/// `tts`'s defaults: each release group's newest weighted first, labeled
/// `latest`.
pub const TTS_DEFAULTS: &str = "[{weigh: {by: [{release: latest}]}, as: latest}]";

/// `tts`'s menu: every family's listed builds, or `family`'s alone,
/// [`TTS_DEFAULTS`], and `default`, `family`'s default checkpoint, or,
/// without one, [`DEFAULT_ZONOS3_MODEL`].
///
/// # Errors
/// As [`TtsFamily::kit`] and its rows.
pub fn tts_menu(family: Option<TtsFamily>) -> BunsenResult<ModelMenu<TtsFamily>> {
    let mut builds = Vec::new();
    for f in TtsFamily::ALL {
        if family.is_none_or(|family| family == f) {
            builds.extend(f.kit()?.rows()?.into_iter().map(|(_, row)| (row, f)));
        }
    }
    let default = family.map_or(DEFAULT_ZONOS3_MODEL, TtsFamily::default_model);
    Ok(ModelMenu::new(
        "speech speak",
        TTS_DEFAULTS,
        default,
        builds,
    ))
}

/// The TTS checkpoint `names` (each `--model`) and `flags` (the selection
/// and preset flags) choose from [`tts_menu`], held to `fit`
/// ([`ModelMenu::with_fit`]), as [`ModelMenu::choose`], and its family.
///
/// # Errors
/// As [`ModelMenu::choose`] and [`tts_menu`].
pub fn choose_tts_model(
    names: &[String],
    flags: &SelectionFlags,
    family: Option<TtsFamily>,
    fit: Option<ModelFit>,
) -> BunsenResult<(String, TtsFamily)> {
    let choice = tts_menu(family)?.with_fit(fit).choose(names, flags)?;
    Ok((choice.spec(), choice.kind))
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
    /// every family, by its name, is itself, of its family.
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
            for (_, row) in family.kit().unwrap().rows().unwrap() {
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
    }
}
