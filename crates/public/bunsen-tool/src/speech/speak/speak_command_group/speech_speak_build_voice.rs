//! `speech speak build-voice`.

use std::path::PathBuf;

use bunsen::{
    errors::BunsenResult,
    kits::speech::tts::driver::{
        TtsDriverConfig,
        TtsVoiceReference,
    },
};
use bunsen_app::{
    choose::run_model_help,
    logging::LogPolicy,
};
use log::LevelFilter;

use crate::{
    speech::speak::{
        SpeechSpeakTask,
        TtsModelArgs,
        TtsPredictorArgs,
        TtsVoiceOutArgs,
    },
    support::ModelTask,
};

/// Builds one checkpoint's voice file from a voice reference.
#[derive(clap::Args, Debug)]
#[command(after_long_help = run_model_help(<SpeechSpeakTask as ModelTask>::EXAMPLES))]
pub struct SpeechSpeakBuildVoiceCommand {
    /// The voice reference (`speech speak collect-voice` makes one).
    pub reference_dir: PathBuf,

    /// The checkpoint the voice is for.
    #[clap(flatten)]
    pub model: TtsModelArgs,

    /// The clone mode.
    ///
    /// The model's first the reference satisfies when omitted (ZONOS3's
    /// `embedding`).
    #[arg(long)]
    pub mode: Option<String>,

    /// Where the voice file goes.
    #[clap(flatten)]
    pub out: TtsVoiceOutArgs,
}

impl SpeechSpeakBuildVoiceCommand {
    /// Builds the voice from the reference and writes it; first,
    /// `--select-help` and `--model list`
    /// ([`TtsModelArgs::answer_early`](crate::speech::speak::TtsModelArgs::answer_early)).
    ///
    /// # Errors
    /// As [`TtsVoiceReference::read_dir`], the model's load and `build_voice`,
    /// and the voice's write.
    pub fn run(&self) -> BunsenResult<()> {
        self.model
            .run
            .try_init_logging(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))?;
        if self.model.answer_early()? {
            return Ok(());
        }
        let reference = TtsVoiceReference::read_dir(&self.reference_dir)?;
        build_voice_file(
            &reference,
            &self.reference_dir,
            &self.model,
            self.mode.as_deref(),
            &self.out,
        )
    }
}

/// The voice built from `reference` for the checkpoint `model` chooses, in
/// `mode`, written where `out` says.
///
/// # Errors
/// The model's load, `build_voice`, and the voice's write.
pub fn build_voice_file(
    reference: &TtsVoiceReference,
    reference_dir: &std::path::Path,
    model: &TtsModelArgs,
    mode: Option<&str>,
    out: &TtsVoiceOutArgs,
) -> BunsenResult<()> {
    let loaded = model.load(|_| Ok(TtsDriverConfig::new()), &TtsPredictorArgs::default())?;
    let voice = loaded.synthesizer.build_voice(reference, mode)?;
    let path = out.write(&voice, reference, reference_dir)?;
    eprintln!(
        "{}: a {} voice for {} (mode {}), from {}",
        path.display(),
        voice.identity.family,
        loaded.model,
        voice.identity.mode,
        reference_dir.display()
    );
    Ok(())
}
