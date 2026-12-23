//! [`TtsFlowArgs`]: a flow-matching take's tone and solve.

use bunsen::{
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenResult,
    },
    kits::speech::tts::voxcpm::{
        CARAMEL_TONES,
        VoxCpmTakeConfig,
        caramel_tone,
    },
    ops::flow::GuidanceWeightSchedule,
};
use clap::builder::PossibleValuesParser;

use crate::speech::speak::TtsFamily;

/// The fewest flow steps a take is solved in: the first is the guidance's
/// zero-init step, which evaluates nothing, so one step would solve no
/// patch (the release refuses fewer, as here).
pub const TTS_MIN_FLOW_STEPS: usize = 2;

/// Caramel's take, over the release's: a named tone, and each patch's flow
/// solve (its steps and guidance weights). Read when the checkpoint loads;
/// refused for another family. For `#[command(flatten)]`.
///
/// The release's stream (caramel.py's `stream`) is `--flow-steps 7`, with
/// `--stream --first-chunk 2 --max-chunk 2`.
#[derive(clap::Args, Clone, Debug, Default)]
pub struct TtsFlowArgs {
    /// Caramel: a tone the release names, spoken as its instruction.
    ///
    /// `normal` is no instruction; each other is the release's instruction
    /// for it (`happy`: "warm, smiling, cheerful tone"). In place of
    /// `--instruct`.
    #[arg(long, value_name = "NAME", value_parser = PossibleValuesParser::new(CARAMEL_TONES.map(|(name, _)| name)))]
    pub tone: Option<String>,

    /// Caramel: each patch's flow steps, at least 2 (the release's 16).
    ///
    /// Fewer is faster and rougher; the release's stream takes 7.
    #[arg(long, value_name = "N", value_parser = parse_flow_steps)]
    pub flow_steps: Option<usize>,

    /// Caramel: the guidance weights' preset (the release's `cosine125_180`).
    ///
    /// The weights over each patch's flow steps, a preset of the release's
    /// by its name.
    #[arg(long, value_name = "PRESET", value_parser = PossibleValuesParser::new(GuidanceWeightSchedule::NAMED.map(|(name, _)| name)))]
    pub guidance_schedule: Option<String>,
}

impl TtsFlowArgs {
    /// The flags given.
    fn given(&self) -> Vec<&'static str> {
        [
            ("--tone", self.tone.is_some()),
            ("--flow-steps", self.flow_steps.is_some()),
            ("--guidance-schedule", self.guidance_schedule.is_some()),
        ]
        .into_iter()
        .filter(|(_, given)| *given)
        .map(|(flag, _)| flag)
        .collect()
    }

    /// Checks that a flag given is `family`'s: Caramel's.
    ///
    /// # Errors
    /// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
    /// for a flag given with a family that solves no flow, naming both.
    pub fn check(
        &self,
        family: TtsFamily,
    ) -> BunsenResult<()> {
        match self.given().first() {
            Some(flag) if family != TtsFamily::Caramel => Err(BunsenError::constraint(format!(
                "{flag} is a {} flag; the checkpoint is a {}",
                TtsFamily::Caramel.name(),
                family.name()
            ))
            .with_blame(BunsenBlame::User)),
            _ => Ok(()),
        }
    }

    /// The instruction `--tone` names: the release's for it, or `None` for
    /// `normal` (no instruction) or no `--tone`.
    pub fn instruction(&self) -> Option<String> {
        self.tone
            .as_deref()
            .and_then(caramel_tone)
            .filter(|instruction| !instruction.is_empty())
            .map(str::to_string)
    }

    /// `release`'s take under the flags: its flow's steps and guidance
    /// weights as given; `None` when neither is, the release's own.
    ///
    /// # Errors
    /// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
    /// for fewer than [`TTS_MIN_FLOW_STEPS`] steps, or a schedule that is not
    /// a preset: what the parser refuses, for flags built in code.
    pub fn take(
        &self,
        release: &VoxCpmTakeConfig,
    ) -> BunsenResult<Option<VoxCpmTakeConfig>> {
        if self.flow_steps.is_none() && self.guidance_schedule.is_none() {
            return Ok(None);
        }
        let mut take = release.clone();
        if let Some(steps) = self.flow_steps {
            take.flow.steps = flow_steps_in_bounds(steps)
                .map_err(|e| BunsenError::constraint(e).with_blame(BunsenBlame::User))?;
        }
        if let Some(name) = &self.guidance_schedule {
            take.flow.weights = GuidanceWeightSchedule::named(name).ok_or_else(|| {
                BunsenError::constraint(format!("no guidance schedule named {name}"))
                    .with_blame(BunsenBlame::User)
            })?;
        }
        Ok(Some(take))
    }
}

/// `--flow-steps`: a count, at least [`TTS_MIN_FLOW_STEPS`].
fn parse_flow_steps(arg: &str) -> Result<usize, String> {
    let steps: usize = arg
        .parse()
        .map_err(|e| format!("{arg:?} is not a step count: {e}"))?;
    flow_steps_in_bounds(steps)
}

/// `steps`, when it is at least [`TTS_MIN_FLOW_STEPS`].
fn flow_steps_in_bounds(steps: usize) -> Result<usize, String> {
    if steps < TTS_MIN_FLOW_STEPS {
        return Err(format!(
            "{steps} flow steps: at least {TTS_MIN_FLOW_STEPS}, as the first is the guidance's \
             zero-init step"
        ));
    }
    Ok(steps)
}

#[cfg(test)]
mod tests {
    use bunsen::errors::{
        BunsenErrorCategory,
        testing::ErrorMatcher,
    };
    use clap::Parser;

    use super::*;

    #[derive(Parser, Debug)]
    struct Cli {
        #[command(flatten)]
        flags: TtsFlowArgs,
    }

    fn flags(argv: &[&str]) -> TtsFlowArgs {
        Cli::try_parse_from([&["tts"], argv].concat())
            .unwrap()
            .flags
    }

    /// Each release tone is its instruction; `normal` and no `--tone` are
    /// none; a name the release lacks is refused when parsed.
    #[test]
    fn test_tone() {
        assert_eq!(
            flags(&["--tone", "happy"]).instruction().as_deref(),
            Some("warm, smiling, cheerful tone")
        );
        for (name, instruction) in CARAMEL_TONES {
            let want = (!instruction.is_empty()).then(|| instruction.to_string());
            assert_eq!(flags(&["--tone", name]).instruction(), want, "{name}");
        }
        assert_eq!(flags(&["--tone", "normal"]).instruction(), None);
        assert_eq!(flags(&[]).instruction(), None);
        assert!(Cli::try_parse_from(["tts", "--tone", "sleepy"]).is_err());
    }

    /// At least two steps, as the release; a count that is not one is
    /// refused.
    #[test]
    fn test_flow_steps_bounds() {
        assert_eq!(flags(&["--flow-steps", "2"]).flow_steps, Some(2));
        assert_eq!(flags(&["--flow-steps", "7"]).flow_steps, Some(7));
        for bad in ["0", "1", "-3", "seven"] {
            assert!(
                Cli::try_parse_from(["tts", "--flow-steps", bad]).is_err(),
                "{bad}"
            );
        }
        let error = parse_flow_steps("1").unwrap_err();
        assert!(error.contains("at least 2"), "{error}");
    }

    /// The take: the release's with the given steps and preset; `None`
    /// without either. A count or name the parser would refuse is refused
    /// here too.
    #[test]
    fn test_take() {
        let release = VoxCpmTakeConfig::new();
        assert!(flags(&[]).take(&release).unwrap().is_none());
        assert!(
            flags(&["--tone", "happy"])
                .take(&release)
                .unwrap()
                .is_none()
        );

        let take = flags(&["--flow-steps", "7"])
            .take(&release)
            .unwrap()
            .unwrap();
        assert_eq!(take.flow.steps, 7);
        assert_eq!(take.flow.weights, release.flow.weights);
        assert_eq!(take.max_patches, release.max_patches);

        let take = flags(&["--guidance-schedule", "flat125"])
            .take(&release)
            .unwrap()
            .unwrap();
        assert_eq!(take.flow.steps, release.flow.steps);
        assert_eq!(take.flow.weights, GuidanceWeightSchedule::FLAT125);
        for (name, schedule) in GuidanceWeightSchedule::NAMED {
            let take = flags(&["--guidance-schedule", name])
                .take(&release)
                .unwrap()
                .unwrap();
            assert_eq!(take.flow.weights, schedule, "{name}");
        }
        assert!(Cli::try_parse_from(["tts", "--guidance-schedule", "steep"]).is_err());

        let one = TtsFlowArgs {
            flow_steps: Some(1),
            ..TtsFlowArgs::default()
        };
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .message_contains("at least 2")
            .assert_err(&one.take(&release));
        let unnamed = TtsFlowArgs {
            guidance_schedule: Some("steep".into()),
            ..TtsFlowArgs::default()
        };
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .message_contains("steep")
            .assert_err(&unnamed.take(&release));
    }

    /// The flags pass for Caramel and are refused for the other families,
    /// naming both; none pass for any.
    #[test]
    fn test_check() {
        for argv in [
            &["--tone", "happy"][..],
            &["--flow-steps", "7"],
            &["--guidance-schedule", "flat125"],
        ] {
            let given = flags(argv);
            given.check(TtsFamily::Caramel).unwrap();
            for family in [TtsFamily::Zonos3, TtsFamily::Qwen3Tts] {
                let error = given.check(family).unwrap_err();
                assert_eq!(error.category(), BunsenErrorCategory::Constraint);
                let want = format!(
                    "{} is a caramel flag; the checkpoint is a {}",
                    argv[0],
                    family.name()
                );
                assert!(error.to_string().contains(&want), "{error}");
            }
        }
        for family in TtsFamily::ALL {
            TtsFlowArgs::default().check(family).unwrap();
        }
    }
}
