//! `speech transcribe live`.

use bunsen::errors::BunsenResult;
use bunsen_app::choose::expr_model_help;

use crate::{
    speech::transcribe::{
        AsrConstructArgs,
        AsrLiveIo,
        Mode,
        SpeechTranscribeTask,
        whisper::WhisperFlags,
    },
    support::ModelTask,
};

/// Transcribes the microphone, as it speaks, with a preset's model for the
/// microphone, or with `--family`, a family's model by name.
///
/// The preset picks the family, the model and when to decode; `--model`,
/// `--emission` and `--vad` change them, `presets show` prints them, and `-v`
/// logs them as the `--family` command they are.
///
/// The host's default input device (or `--input-device`) is opened at the
/// model's rate when it offers that, and at its own default rate
/// otherwise, resampled here. The capture callback hands its buffers,
/// downmixed to mono, to the main thread, which batches them into pushes,
/// anchors the stream's clock at each push's capture time, and publishes
/// what the driver emits (`--publish`): each decode's statements, by default
/// a line each on stdout, and, under `--emission drafting`, a draft of the
/// speech so far, on stderr and redrawn in place on a terminal. Times are
/// the wall clock's: the stream's start is when capture began. Ctrl-C, or
/// `--seconds`, ends the stream
/// cleanly: the speech past the last commit is decoded before the process
/// exits.
#[derive(clap::Args, Debug)]
#[command(after_long_help = expr_model_help(<SpeechTranscribeTask as ModelTask>::EXAMPLES))]
pub struct SpeechTranscribeLiveCommand {
    #[clap(flatten)]
    pub preset: AsrConstructArgs,

    #[clap(flatten)]
    pub whisper: WhisperFlags,

    #[clap(flatten)]
    pub io: AsrLiveIo,
}

impl SpeechTranscribeLiveCommand {
    pub fn run(&self) -> BunsenResult<()> {
        self.io.try_init_logging()?;
        let fit = self
            .preset
            .fit(&self.io.device, self.io.precision.load_policy())?;
        let run = self.preset.choose(Mode::Live, fit)?;
        self.whisper.check_family(run.family)?;
        self.io
            .run(run.family, &run.model, &self.whisper, &run.streaming)
    }
}
