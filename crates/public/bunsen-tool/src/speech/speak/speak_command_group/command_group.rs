//! The `speech speak` command group.

use bunsen::errors::BunsenResult;

use super::{
    speech_speak_build_voice::SpeechSpeakBuildVoiceCommand,
    speech_speak_clone::SpeechSpeakCloneCommand,
    speech_speak_collect_voice::SpeechSpeakCollectVoiceCommand,
    speech_speak_run::SpeechSpeakRunCommand,
    speech_speak_voices::SpeechSpeakVoicesCommand,
};
use crate::{
    speech::speak::SpeechSpeakTask,
    support::{
        ModelFetchCommand,
        ModelListCommand,
    },
};

/// `bunsen-tool speech speak`'s commands: text to speech with every TTS
/// family's checkpoints (ZONOS3-Mini, Qwen3-TTS, Caramel-2). `run` speaks a
/// text in a voice to a WAV file or a speaker; `voices` lists a checkpoint's
/// stock voices; `list` and `fetch` are the checkpoints'. Cloning is in two
/// steps: `collect-voice` makes a model-free reference from clips,
/// `build-voice` makes a checkpoint's voice file from a reference; `clone` does
/// both.
#[derive(clap::Args, Debug)]
pub struct SpeechSpeakCommandGroup {
    #[clap(subcommand)]
    command: SpeechSpeakSubCommand,
}

#[derive(clap::Subcommand, Debug)]
pub enum SpeechSpeakSubCommand {
    /// Speaks a text in a voice, to a WAV file or a speaker.
    ///
    /// The text, from the arguments or stdin, normalized as the model's
    /// release normalizes it, split into takes at its sentences, each decoded
    /// whole and mastered as the release masters it: written as mono 16-bit
    /// audio at the model's rate, played, or both.
    Run(Box<SpeechSpeakRunCommand>),

    /// The checkpoint's stock voices: language, style, gender.
    ///
    /// Reads only the voices' files or the config (asking first when they
    /// must be fetched, unless `--yes`), not the model.
    Voices(Box<SpeechSpeakVoicesCommand>),

    /// The checkpoints bunsen knows by name, by family.
    ///
    /// Each one's origin, and each of its files' path in its repo and whether
    /// it is cached.
    List(ModelListCommand<SpeechSpeakTask>),

    /// Brings every file of the named checkpoints into the weights cache.
    Fetch(ModelFetchCommand<SpeechSpeakTask>),

    /// Collects reference clips into a voice reference, for any model to clone.
    ///
    /// The clips are copied into the reference directory as they are, at their
    /// own rate and channels, with `reference.json`: each clip's hash and
    /// geometry, and what is given of the voice (its name, transcript,
    /// language). Loads no model.
    CollectVoice(Box<SpeechSpeakCollectVoiceCommand>),

    /// Builds one checkpoint's voice file from a voice reference.
    ///
    /// The checkpoint's encoder reads the reference's clips (resampled and
    /// mixed as it was trained) into a voice of its own tensors, which `speech
    /// speak run --voice-file` (or `--voice NAME --voice-dir DIR`) speaks in.
    BuildVoice(Box<SpeechSpeakBuildVoiceCommand>),

    /// Clones a voice from reference clips: `collect-voice`, then
    /// `build-voice`.
    ///
    /// The reference is kept, so the voice can be built again for another
    /// checkpoint.
    Clone(Box<SpeechSpeakCloneCommand>),
}

impl SpeechSpeakCommandGroup {
    /// Runs the command.
    pub fn run(&self) -> BunsenResult<()> {
        match &self.command {
            SpeechSpeakSubCommand::Run(cmd) => cmd.run(),
            SpeechSpeakSubCommand::Voices(cmd) => cmd.run(),
            SpeechSpeakSubCommand::List(cmd) => cmd.run(),
            SpeechSpeakSubCommand::Fetch(cmd) => cmd.run(),
            SpeechSpeakSubCommand::CollectVoice(cmd) => cmd.run(),
            SpeechSpeakSubCommand::BuildVoice(cmd) => cmd.run(),
            SpeechSpeakSubCommand::Clone(cmd) => cmd.run(),
        }
    }
}
