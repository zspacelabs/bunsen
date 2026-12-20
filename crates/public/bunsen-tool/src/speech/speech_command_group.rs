//! The `speech` command group.

use bunsen::errors::BunsenResult;

use crate::speech::{
    SpeechProbeCommand,
    diarize::SpeechDiarizeCommandGroup,
    speak::SpeechSpeakCommandGroup,
    transcribe::SpeechTranscribeCommandGroup,
};

/// `bunsen-tool speech`'s task groups, `transcribe`, `diarize` and `speak`,
/// and `probe`.
#[derive(clap::Args, Debug)]
pub struct SpeechCommandGroup {
    #[clap(subcommand)]
    command: SpeechSubCommand,
}

#[derive(clap::Subcommand, Debug)]
enum SpeechSubCommand {
    /// Speech to text, with a preset or a family's model.
    ///
    /// Audio files (`transcribe run`) or the microphone (`transcribe live`),
    /// by a preset, a model chosen by what it is for, or by `--family`; the
    /// models (`list`, `fetch`), the presets (`presets`), and a Whisper
    /// checkpoint's scan (`inspect`).
    Transcribe(Box<SpeechTranscribeCommandGroup>),

    /// Who spoke when, with NVIDIA's Sortformer.
    ///
    /// Audio files (`diarize run`) or the microphone (`diarize live`), and
    /// the models (`list`, `fetch`): `nvidia/nemotron-3-diarization` by
    /// default.
    Diarize(Box<SpeechDiarizeCommandGroup>),

    /// Text to speech with ZONOS3-Mini or Qwen3-TTS.
    ///
    /// A text spoken to a WAV file or a speaker (`speak run`), the stock voices
    /// (`speak voices`), and the checkpoints (`speak list`, `speak fetch`).
    Speak(Box<SpeechSpeakCommandGroup>),

    /// A catalog extension for a Hub repo's speech model.
    ///
    /// Its kit named with `--family`; a variant contract's `probed` or
    /// `stated` form by the repo's files, a stated geometry read from the
    /// checkpoint where the kit can (else `--arg geometry=@FILE`); checked
    /// over the catalog, then written to stdout or `-o`.
    Probe(Box<SpeechProbeCommand>),
}

impl SpeechCommandGroup {
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            SpeechSubCommand::Transcribe(cmd) => cmd.run(),
            SpeechSubCommand::Diarize(cmd) => cmd.run(),
            SpeechSubCommand::Speak(cmd) => cmd.run(),
            SpeechSubCommand::Probe(cmd) => cmd.run(),
        }
    }
}
