//! How `speech speak` chooses a checkpoint: [`SpeechSpeakTask`].
use bunsen::{
    data::builds::KitFactory,
    errors::BunsenResult,
    kits::speech::tts::voxcpm::pretrained::DEFAULT_CARAMEL_MODEL,
};
use bunsen_app::choose::ModelExample;
use clap::{
    ValueEnum,
    builder::PossibleValue,
};

use crate::{
    speech::speak::TtsFamily,
    support::ModelTask,
};

/// `speech speak`: every TTS family's checkpoints, the newest release
/// first.
#[derive(Debug)]
pub struct SpeechSpeakTask;

impl ModelTask for SpeechSpeakTask {
    type Family = TtsFamily;

    const COMMAND: &'static str = "speech speak";
    /// Each release group's newest weighted first, labeled `latest`.
    const DEFAULTS: &'static str = "[{weigh: {by: [{release: latest}]}, as: latest}]";
    const EXAMPLES: &'static [ModelExample] = &[
        ModelExample {
            model: "caramel-2",
            what: "Caramel-2, the default",
        },
        ModelExample {
            model: "zonos3-mini",
            what: "ZONOS3 Mini",
        },
        ModelExample {
            model: "zonos3-mini{speaker_mode: Embedding}",
            what: "ZONOS3 Mini, its speaker given as an embedding",
        },
        ModelExample {
            model: "qwen3-tts{placement: Interleaved}",
            what: "a Qwen3-TTS, its text interleaved with the speech",
        },
    ];

    fn families() -> BunsenResult<Vec<TtsFamily>> {
        Ok(TtsFamily::ALL.to_vec())
    }

    fn family_name(family: TtsFamily) -> &'static str {
        family.name()
    }

    fn family_value(family: TtsFamily) -> PossibleValue {
        family.to_possible_value().expect("every family is a value")
    }

    fn kits(family: TtsFamily) -> BunsenResult<Vec<Box<dyn KitFactory>>> {
        Ok(vec![family.kit()?])
    }

    /// The family's default checkpoint, or across families
    /// [`DEFAULT_CARAMEL_MODEL`].
    fn default_model(family: Option<TtsFamily>) -> BunsenResult<String> {
        Ok(family
            .map_or(DEFAULT_CARAMEL_MODEL, TtsFamily::default_model)
            .to_string())
    }
}

#[cfg(test)]
mod tests {
    use bunsen::kits::speech::tts::zonos3::pretrained::DEFAULT_ZONOS3_MODEL;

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
        let choice =
            SpeechSpeakTask::choose(family, &choose.model, &choose.flags(&[]).unwrap(), None)
                .unwrap();
        (choice.spec(), choice.kind)
    }

    /// The default is Caramel-2's, or the family's; every listed checkpoint of
    /// every family, by its name, is itself, of its family.
    #[test]
    fn test_choose() {
        assert_eq!(
            choose(&[]),
            (DEFAULT_CARAMEL_MODEL.to_string(), TtsFamily::Caramel)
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

    /// A run's patch, in `--model`'s expression or as `--patch`, lands on the
    /// chosen checkpoint's lookup, and the kit's policy takes it: the model's
    /// behaviour, set as ASR's is. A `--patch` goes over the expression's.
    #[test]
    fn test_patch_is_the_policy() {
        use bunsen::kits::speech::tts::{
            qwen3_tts::{
                Qwen3TtsPolicy,
                pretrained::default_qwen3_tts_factory,
                prompt::Qwen3TtsTextPlacement,
            },
            zonos3::{
                Zonos3Policy,
                driver::Zonos3SpeakerMode,
                pretrained::default_zonos3_factory,
            },
        };

        let spec = |argv: &[&str]| {
            choose_args(argv)
                .choose(SpeechSpeakTask::menu(None).unwrap(), &[], None)
                .unwrap()
                .spec
        };
        let zonos3 = spec(&[
            "--model",
            "zonos3-mini",
            "--patch",
            "{speaker_mode: Embedding}",
        ]);
        let policy = default_zonos3_factory()
            .resolve_presets(&zonos3, &Zonos3Policy::default())
            .unwrap()
            .config;
        assert_eq!(policy.speaker_mode, Some(Zonos3SpeakerMode::Embedding));

        let qwen = spec(&[
            "--model",
            "qwen3-tts-12hz-0.6b-customvoice",
            "--patch",
            "{placement: Interleaved}",
        ]);
        let policy = default_qwen3_tts_factory()
            .resolve_presets(&qwen, &Qwen3TtsPolicy::default())
            .unwrap()
            .config;
        assert_eq!(policy.placement, Qwen3TtsTextPlacement::Interleaved);

        let zonos3 = spec(&["--model", "zonos3-mini{speaker_mode: Embedding}"]);
        let policy = default_zonos3_factory()
            .resolve_presets(&zonos3, &Zonos3Policy::default())
            .unwrap()
            .config;
        assert_eq!(policy.speaker_mode, Some(Zonos3SpeakerMode::Embedding));

        let qwen = spec(&[
            "--model",
            "qwen3-tts-12hz-0.6b-customvoice{placement: Interleaved}",
            "--patch",
            "{placement: Upfront}",
        ]);
        let policy = default_qwen3_tts_factory()
            .resolve_presets(&qwen, &Qwen3TtsPolicy::default())
            .unwrap()
            .config;
        assert_eq!(policy.placement, Qwen3TtsTextPlacement::Upfront);
    }
}
