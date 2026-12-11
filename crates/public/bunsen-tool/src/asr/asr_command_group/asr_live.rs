//! `speech transcribe live`.

use bunsen::errors::BunsenResult;

use crate::asr::{
    AsrConstructArgs,
    AsrLiveIo,
    Mode,
    whisper::WhisperFlags,
    with_flags,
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
pub struct AsrLiveCommand {
    #[clap(flatten)]
    pub preset: AsrConstructArgs,

    #[clap(flatten)]
    pub whisper: WhisperFlags,

    #[clap(flatten)]
    pub io: AsrLiveIo,
}

impl AsrLiveCommand {
    pub fn run(&self) -> BunsenResult<()> {
        self.io.init_logging()?;
        let fit = self
            .preset
            .fit(&self.io.device, self.io.precision.load_policy())?;
        let run = self.preset.choose(Mode::Live, fit)?;
        self.whisper.check_family(run.family)?;
        with_flags!(run.family, self.whisper, flags => self.io.run(
            run.family,
            &run.model,
            &flags,
            &run.streaming,
        ))
    }
}
