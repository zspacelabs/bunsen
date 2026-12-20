//! `speech speak clone`.

use std::path::PathBuf;

use bunsen::{
    errors::BunsenResult,
    kits::speech::tts::driver::TtsVoiceReference,
};
use bunsen_app::{
    choose::run_model_help,
    logging::LogPolicy,
};
use log::LevelFilter;

use super::{
    build_voice_file,
    describe_reference,
};
use crate::{
    speech::speak::{
        SpeechSpeakTask,
        TtsAnnotationArgs,
        TtsModelArgs,
        TtsVoiceOutArgs,
    },
    support::ModelTask,
};

/// Clones a voice from clips: `speech speak collect-voice`, then `speech speak
/// build-voice`.
#[derive(clap::Args, Debug)]
#[command(after_long_help = run_model_help(<SpeechSpeakTask as ModelTask>::EXAMPLES))]
pub struct SpeechSpeakCloneCommand {
    /// The reference directory to make, new or empty.
    ///
    /// The voice can be built again from it, for another checkpoint.
    pub reference_dir: PathBuf,

    /// The reference clips, any rate and channels: copied in as they are.
    #[arg(required = true)]
    pub clips: Vec<PathBuf>,

    /// What is given of the voice.
    #[clap(flatten)]
    pub annotations: TtsAnnotationArgs,

    /// The checkpoint the voice is for.
    #[clap(flatten)]
    pub model: TtsModelArgs,

    /// The clone mode; the model's first the reference satisfies when omitted.
    #[arg(long)]
    pub mode: Option<String>,

    /// Where the voice file goes.
    #[clap(flatten)]
    pub out: TtsVoiceOutArgs,
}

impl SpeechSpeakCloneCommand {
    /// Collects the reference, then builds the voice from it; first,
    /// `--select-help` and `--model list`
    /// ([`TtsModelArgs::answer_early`](crate::speech::speak::TtsModelArgs::answer_early)).
    ///
    /// # Errors
    /// As [`TtsVoiceReference::collect`] and [`build_voice_file`].
    pub fn run(&self) -> BunsenResult<()> {
        self.model
            .run
            .try_init_logging(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))?;
        if self.model.answer_early()? {
            return Ok(());
        }
        let reference = TtsVoiceReference::collect(
            &self.reference_dir,
            &self.clips,
            &self.annotations.annotations(),
        )?;
        eprintln!("{}", describe_reference(&reference, &self.reference_dir));
        build_voice_file(
            &reference,
            &self.reference_dir,
            &self.model,
            self.mode.as_deref(),
            &self.out,
        )
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[derive(Parser, Debug)]
    struct Cli {
        #[command(flatten)]
        clone: SpeechSpeakCloneCommand,
    }

    /// The reference directory and clips are positional; the voice goes to
    /// exactly one of `-o` and `--voice-dir`; the annotations and the mode
    /// carry through.
    #[test]
    fn test_args() {
        let cli = Cli::try_parse_from([
            "clone",
            "ada.voice-ref",
            "a.wav",
            "b.mp3",
            "--voice-dir",
            "voices",
            "--name",
            "Ada",
            "--transcript",
            "hello",
            "--mode",
            "embedding",
        ])
        .unwrap()
        .clone;
        assert_eq!(cli.reference_dir, PathBuf::from("ada.voice-ref"));
        assert_eq!(cli.clips, [PathBuf::from("a.wav"), PathBuf::from("b.mp3")]);
        assert_eq!(cli.out.voice_dir, Some(PathBuf::from("voices")));
        assert_eq!(cli.mode.as_deref(), Some("embedding"));
        let annotations = cli.annotations.annotations();
        assert_eq!(annotations.name.as_deref(), Some("Ada"));
        assert_eq!(annotations.transcript.as_deref(), Some("hello"));

        for bad in [
            vec!["clone", "src", "a.wav"],
            vec!["clone", "src", "-o", "v.voice.safetensors"],
            vec!["clone", "src", "a.wav", "-o", "v", "--voice-dir", "d"],
        ] {
            assert!(Cli::try_parse_from(bad.clone()).is_err(), "{bad:?}");
        }
    }
}
