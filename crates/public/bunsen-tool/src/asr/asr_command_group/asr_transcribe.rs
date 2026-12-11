//! `speech transcribe run`.

use bunsen::errors::BunsenResult;

use crate::asr::{
    AsrConstructArgs,
    AsrTranscribeIo,
    Mode,
    whisper::WhisperFlags,
    with_flags,
};

/// Transcribes audio files with a preset's model for files, or with
/// `--family`, a family's model by name.
///
/// Each file is decoded at the model's rate (16 kHz, mono) and streamed
/// through the family's stream driver, a push at a time. The preset picks the
/// family, the model and when to decode; `--model`, `--emission` and `--vad`
/// change them, `presets show` prints them, and `-v` logs them as the
/// `--family` command they are, with the model's info card and how long each
/// transcript took. `--json` records the preset and its recipe with each
/// transcript.
#[derive(clap::Args, Debug)]
pub struct AsrTranscribeCommand {
    #[clap(flatten)]
    pub preset: AsrConstructArgs,

    #[clap(flatten)]
    pub whisper: WhisperFlags,

    #[clap(flatten)]
    pub io: AsrTranscribeIo,
}

impl AsrTranscribeCommand {
    pub fn run(&self) -> BunsenResult<()> {
        self.io.init_logging()?;
        let fit = self
            .preset
            .fit(&self.io.device, self.io.precision.load_policy())?;
        let run = self.preset.choose(Mode::Offline, fit)?;
        self.whisper.check_family(run.family)?;
        with_flags!(run.family, self.whisper, flags => self.io.run(
            run.family,
            &run.model,
            &flags,
            &run.streaming,
            run.stamp.as_ref(),
        ))
    }
}
