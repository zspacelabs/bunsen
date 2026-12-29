//! `speech speak run`.

use std::{
    path::PathBuf,
    time::{
        Instant,
        SystemTime,
        UNIX_EPOCH,
    },
};

use bunsen::{
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenResult,
    },
    kits::{
        speech::tts::{
            TtsStop,
            driver::{
                TtsChunkPolicy,
                TtsDriverConfig,
                TtsEvent,
                TtsRequest,
                TtsSpeech,
                TtsSynthesizer,
                TtsVoiceChoice,
                TtsVoicePrint,
                TtsVoiceReference,
            },
        },
        support::text::TextNormalizationConfig,
    },
    support::audio::save_wav_mono,
};
use bunsen_app::{
    choose::run_model_help,
    logging::LogPolicy,
};
use log::LevelFilter;

use crate::{
    speech::speak::{
        SpeechSpeakTask,
        TtsFamily,
        TtsFamilyArgs,
        TtsLoaded,
        TtsModelArgs,
        TtsSamplingArgs,
        read_voice_file,
    },
    support::{
        ModelTask,
        text_or_stdin,
    },
};

/// What `speech speak run --master` masters each take with.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum TtsMasterChoice {
    /// The model's release's chain
    /// ([`TtsFamily::release_master`]); none for a release without one.
    Release,

    /// None: each take as the model renders it.
    None,
}

/// Speaks a text, to a WAV file.
#[derive(clap::Args, Debug)]
#[command(after_long_help = run_model_help(<SpeechSpeakTask as ModelTask>::EXAMPLES))]
pub struct SpeechSpeakRunCommand {
    /// The checkpoint, and how it loads.
    #[clap(flatten)]
    model: TtsModelArgs,

    /// The voice the speech is in.
    ///
    /// A stock voice (`speech speak voices` lists them), else a voice file in
    /// `--voice-dir`.
    ///
    /// The model's default voice when omitted: ZONOS3's Savannah, Caramel-2's
    /// caramel-2-female (Caramel-2 TR's caramel-2-tr-female-2); Qwen3-TTS
    /// has none, and needs one named.
    #[arg(long)]
    voice: Option<String>,

    /// A voice directory, for `--voice` names that are not stock voices.
    ///
    /// `--voice NAME` is its `NAME.voice.safetensors` (`speech speak
    /// build-voice --voice-dir` writes them).
    #[arg(long)]
    voice_dir: Option<PathBuf>,

    /// A voice file to speak in (`build-voice` makes one), in place of
    /// `--voice`.
    #[arg(long, conflicts_with_all = ["voice", "describe", "voice_reference"])]
    voice_file: Option<PathBuf>,

    /// A voice reference to speak in, in place of `--voice`.
    ///
    /// It is built for this run alone; nothing is written.
    #[arg(long, conflicts_with_all = ["voice", "describe"])]
    voice_reference: Option<PathBuf>,

    /// A voice described in words, in place of `--voice`.
    ///
    /// For a model that designs one (Qwen3-TTS `VoiceDesign`).
    #[arg(long, conflicts_with = "voice")]
    describe: Option<String>,

    /// A style instruction, for a model that takes one.
    ///
    /// Qwen3-TTS `CustomVoice` 1.7B and Caramel (a tone, in words; `--tone`
    /// names the release's) take one; a model that takes none refuses it
    /// unless `--strip-instruction`.
    #[arg(long, conflicts_with = "tone")]
    instruct: Option<String>,

    /// Drop the instruction, with a note, for a model that takes none.
    #[arg(long)]
    strip_instruction: bool,

    /// Where the speech is written: a mono 16-bit WAV file at the model's
    /// rate.
    ///
    /// Needed unless the speech is played (`--play`, with `live`).
    #[arg(long, short, value_name = "FILE")]
    out: Option<PathBuf>,

    /// Whether, and where, the speech is played.
    #[cfg(feature = "live")]
    #[clap(flatten)]
    playback: crate::speech::speak::PlaybackArgs,

    /// How the text is normalized: `release` (the default), or specs, in order.
    ///
    /// `release` is the model's release's; a spec names a normalizer, as
    /// `text normalize` takes them, and repeated they run in order. The
    /// release's is ZONOS3's Zyphra normalizer (line breaks collapsed,
    /// then numbers, money and dates spoken), Qwen3-TTS's and Caramel's the
    /// text as typed.
    /// A spec: `none`, `collapse-line-breaks`, `zyphra`, `tokenizers:NFKC`,
    /// `FILE.json`, ... (`text normalizers` lists them).
    #[arg(long = "normalize", value_name = "SPEC")]
    normalizers: Vec<String>,

    /// How each take is mastered: `release` (the default), or `none`.
    ///
    /// `release` is the model's release's chain: Caramel's high-passes at
    /// 72 Hz, adds +1 dB of presence at 2.7 kHz, round-trips the take
    /// through Opus (by an `ffmpeg` with libopus on the PATH, in a build with
    /// the `video` feature; else skipped, with a note, logged at `-v` when
    /// `--master` is left out and a warning when it is named) and normalizes to
    /// -16 LUFS under a peak limiter; ZONOS3's and Qwen3-TTS's releases
    /// master nothing. A stream is not mastered: with `--stream` the
    /// release's chain is skipped, with a note, and `--master release` is
    /// refused.
    #[arg(long, value_enum, value_name = "CHAIN")]
    master: Option<TtsMasterChoice>,

    /// The text's language, as one of the model's keys.
    ///
    /// ZONOS3's request codes (`en_us`, `fr_fr`) or a language tag;
    /// Qwen3-TTS's languages (`english`, `sichuan_dialect`) or `auto`;
    /// Caramel-2's `en` (its fine-tunes': `hi`, `mr`, `en`; `tr`). The model's
    /// default when omitted (ZONOS3's `en_us`, Qwen3-TTS's `auto`, a Caramel
    /// row's first: Caramel-2's `en`).
    #[arg(long)]
    language: Option<String>,

    /// How the takes are sampled.
    #[clap(flatten)]
    sampling: TtsSamplingArgs,

    /// The flags one family alone takes.
    #[clap(flatten)]
    family_args: TtsFamilyArgs,

    /// Speak the text as one take, however long.
    ///
    /// A long text is otherwise spoken as several takes, split at its
    /// sentences (about 20 seconds each), joined by a short pause.
    #[arg(long)]
    no_split: bool,

    /// The longest take, in seconds; as long as the model allows when
    /// omitted.
    #[arg(long)]
    max_seconds: Option<f64>,

    /// Speak as a stream: each take's audio as its frames are decoded.
    ///
    /// With `--play`, playback starts within `--prebuffer-ms` of the first
    /// audio, while the rest is synthesized. The audio is the same as
    /// without it, unmastered (`--master`), and for Caramel the first of
    /// each take's candidates (`--best-of`, skipped with a note); the summary
    /// adds when the first audio came.
    #[arg(long)]
    stream: bool,

    /// With `--stream`, the frames of a take's first decode.
    ///
    /// Each later decode waits for as many more frames as were decoded
    /// before it, up to `--max-chunk`: 1, 2, 4, 8, 15, ... by default.
    /// Caramel's frames are patches; its release streams 2 at a time
    /// (`--first-chunk 2 --max-chunk 2`, with `--flow-steps 7`).
    #[arg(long, default_value_t = 1, requires = "stream")]
    first_chunk: usize,

    /// With `--stream`, the most frames of one decode.
    #[arg(long, default_value_t = 15, requires = "stream")]
    max_chunk: usize,

    /// The text; stdin when omitted (words joined by spaces).
    text: Vec<String>,
}

impl SpeechSpeakRunCommand {
    /// Speaks the text; first, `--select-help` and `--model list`
    /// ([`TtsModelArgs::answer_early`](crate::speech::speak::TtsModelArgs::answer_early)).
    pub fn run(&self) -> BunsenResult<()> {
        self.model
            .run
            .try_init_logging(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))?;
        if self.model.answer_early()? {
            return Ok(());
        }
        #[cfg(feature = "live")]
        let playback = self.playback.open()?;
        #[cfg(feature = "live")]
        let playing = playback.is_some();
        #[cfg(not(feature = "live"))]
        let playing = false;
        if self.out.is_none() && !playing {
            return Err(BunsenError::constraint(
                "nowhere for the speech to go: name a file with --out, or --play it",
            )
            .with_blame(BunsenBlame::User));
        }
        let text = self.read_text()?;
        let TtsLoaded {
            synthesizer,
            model,
            family,
        } = self
            .model
            .load(|family| self.driver_config(family), &self.family_args)?;

        let seed = self.sampling.seed.unwrap_or_else(clock_seed);
        let mut request = self.request(text, seed);
        if let Some(voice) = self.user_voice(synthesizer.as_ref())? {
            request.voice = voice;
        }
        let started = Instant::now();
        let mut first_audio = None;
        #[cfg(feature = "live")]
        let mut underruns = None;
        let speech = if self.stream {
            let chunks = TtsChunkPolicy::new()
                .with_first(self.first_chunk)
                .with_max(self.max_chunk);
            let mut stream = synthesizer.stream(&request, chunks)?;
            #[cfg(feature = "live")]
            let mut live = match &playback {
                Some(playback) => {
                    eprintln!(
                        "# playing on {} as it is spoken; Ctrl-C to stop",
                        playback.name()
                    );
                    Some(playback.start_stream(stream.sample_rate(), self.playback.prebuffer_ms)?)
                }
                None => None,
            };
            let mut speech = TtsSpeech {
                samples: Vec::new(),
                sample_rate: stream.sample_rate(),
                takes: Vec::new(),
                notes: Vec::new(),
            };
            while let Some(event) = stream.next_event()? {
                match event {
                    TtsEvent::Audio(samples) => {
                        first_audio.get_or_insert_with(|| started.elapsed().as_secs_f64());
                        #[cfg(feature = "live")]
                        if let Some(live) = &mut live {
                            live.push(&samples);
                        }
                        speech.samples.extend(samples);
                    }
                    TtsEvent::Notes(notes) => speech.notes.extend(notes),
                    TtsEvent::TakeEnd { info, .. } => speech.takes.push(info),
                    TtsEvent::TakeStart { .. } => {}
                }
                #[cfg(feature = "live")]
                if live.as_ref().is_some_and(|live| live.stopped()) {
                    break;
                }
            }
            #[cfg(feature = "live")]
            {
                underruns = live.map(|live| live.finish());
            }
            speech
        } else {
            synthesizer.synthesize(&request)?
        };
        let spoken = started.elapsed().as_secs_f64();
        // The release's own master, applied because `--master` was left out:
        // its notes (a step a build cannot run, a stream left unmastered) are
        // info; asked for by name, or any other stage's, they are warnings.
        let default_master = self
            .master
            .is_none()
            .then(|| family.release_master().map(|master| master.name))
            .flatten();
        for note in &speech.notes {
            if default_master.as_deref() == Some(note.stage.as_str()) {
                log::info!("{}: {}", note.stage, note.note);
            } else {
                log::warn!("{}: {}", note.stage, note.note);
            }
        }
        if speech.takes.iter().any(|take| take.stop == TtsStop::Budget) {
            log::warn!("a take ran out of frames before it ended: raise --max-seconds");
        }
        if let Some(out) = &self.out {
            save_wav_mono(out, &speech.samples, speech.sample_rate)?;
        }
        let steps: usize = speech.takes.iter().map(|take| take.steps).sum();
        let place = self
            .out
            .as_ref()
            .map_or_else(|| "the speech".to_string(), |out| out.display().to_string());
        let voice = self
            .voice
            .clone()
            .or_else(|| {
                self.voice_file
                    .as_ref()
                    .or(self.voice_reference.as_ref())
                    .map(|p| p.display().to_string())
            })
            .or_else(|| self.describe.as_ref().map(|_| "a described".to_string()))
            .or_else(|| synthesizer.capabilities().default_voice.clone())
            .unwrap_or_else(|| "the default".to_string());
        eprintln!(
            "{place}: {:.2} s in {voice}'s voice ({model}), seed {seed}; {} takes synthesized \
             in {spoken:.2} s ({steps} steps, {:.1} a second){}",
            speech.seconds(),
            speech.takes.len(),
            steps as f64 / spoken,
            first_audio.map_or_else(String::new, |s| format!("; first audio at {s:.2} s")),
        );
        #[cfg(feature = "live")]
        if let Some(underruns) = underruns
            && underruns > 0
        {
            log::warn!(
                "playback ran dry {underruns} times: synthesis is slower than real time; raise \
                 --prebuffer-ms"
            );
        }
        #[cfg(feature = "live")]
        if !self.stream
            && let Some(playback) = &playback
        {
            eprintln!("# playing on {}; Ctrl-C to stop", playback.name());
            playback.play(&speech.samples, speech.sample_rate)?;
        }
        Ok(())
    }

    /// The text: the arguments, or stdin without any.
    ///
    /// # Errors
    /// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
    /// for no text; a read's failure.
    fn read_text(&self) -> BunsenResult<String> {
        let words = (!self.text.is_empty()).then(|| self.text.join(" "));
        let text = text_or_stdin(words.as_deref())?;
        if text.trim().is_empty() {
            return Err(BunsenError::constraint("no text to speak").with_blame(BunsenBlame::User));
        }
        Ok(text)
    }

    /// A cloned voice the flags name, for `synthesizer`: `--voice-file`;
    /// `--voice-reference`, built now; or `--voice NAME` that is not one of
    /// its stock voices, from `--voice-dir`. `None`, the request's own.
    ///
    /// # Errors
    /// The file's or the reference's read; the build's; and
    /// [`Absent`](bunsen::errors::BunsenErrorCategory::Absent) for a `--voice`
    /// that is neither a stock voice nor in `--voice-dir`.
    fn user_voice(
        &self,
        synthesizer: &dyn TtsSynthesizer,
    ) -> BunsenResult<Option<TtsVoiceChoice>> {
        if let Some(path) = &self.voice_file {
            return Ok(Some(TtsVoiceChoice::Print(TtsVoicePrint::read(path)?)));
        }
        if let Some(dir) = &self.voice_reference {
            let reference = TtsVoiceReference::read_dir(dir)?;
            return Ok(Some(TtsVoiceChoice::Print(
                synthesizer.build_voice(&reference, None)?,
            )));
        }
        match (&self.voice, &self.voice_dir) {
            (Some(name), Some(dir)) if !synthesizer.voices().iter().any(|v| &v.name == name) => {
                Ok(Some(TtsVoiceChoice::Print(read_voice_file(dir, name)?)))
            }
            _ => Ok(None),
        }
    }

    /// The request: the text in the flags' voice, language and instruction
    /// (`--instruct`, or `--tone`'s), seeded, at their sampling and length.
    fn request(
        &self,
        text: String,
        seed: u64,
    ) -> TtsRequest {
        let voice = match (&self.voice, &self.describe) {
            (Some(name), _) => TtsVoiceChoice::Stock(name.clone()),
            (None, Some(description)) => TtsVoiceChoice::Described(description.clone()),
            (None, None) => TtsVoiceChoice::Default,
        };
        let mut request = TtsRequest::new(text)
            .with_voice(voice)
            .with_seed(seed)
            .with_sampling(self.sampling.overrides());
        request.language.clone_from(&self.language);
        request.instruction = self
            .instruct
            .clone()
            .or_else(|| self.family_args.flow.instruction());
        request.max_seconds = self.max_seconds;
        request
    }

    /// The driver's config for `family`: the flags' normalization,
    /// mastering, splitting and instruction stripping. The release's
    /// mastering is the default, as its normalization is; a stream skips it,
    /// and the driver's note says so (as it says a stream skips Caramel's
    /// best-of).
    ///
    /// # Errors
    /// A spec's, as [`TextNormalizationConfig::parse_specs`] reads it;
    /// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
    /// for `--master release` with `--stream`, which masters no take, or
    /// `--best-of` over 1 with `--stream`
    /// ([`TtsFlowArgs::check_stream`](crate::speech::speak::TtsFlowArgs::check_stream)).
    fn driver_config(
        &self,
        family: TtsFamily,
    ) -> BunsenResult<TtsDriverConfig> {
        let normalization = match self.normalizers.as_slice() {
            [] => family.release_normalization(),
            [only] if only == "release" => family.release_normalization(),
            specs => TextNormalizationConfig::parse_specs(specs)?,
        };
        let master = match self.master {
            Some(TtsMasterChoice::Release) if self.stream => {
                return Err(BunsenError::constraint(
                    "--master release masters whole takes, and a stream (--stream) is not \
                     mastered: drop one of them",
                )
                .with_blame(BunsenBlame::User));
            }
            Some(TtsMasterChoice::None) => None,
            Some(TtsMasterChoice::Release) | None => family.release_master(),
        };
        self.family_args.flow.check_stream(self.stream)?;
        Ok(TtsDriverConfig::new()
            .with_normalization(normalization)
            .with_master(master)
            .with_split(!self.no_split)
            .with_strip_instruction(self.strip_instruction))
    }
}

/// A seed from the clock: its nanoseconds, below 2^31 (as the release's
/// random seeds are).
fn clock_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    u64::from(nanos) % (1 << 31)
}

#[cfg(test)]
mod tests {
    use bunsen::errors::testing::ErrorMatcher;
    use clap::Parser;

    use super::*;

    #[derive(Parser, Debug)]
    struct Cli {
        #[command(flatten)]
        run: SpeechSpeakRunCommand,
    }

    fn cli(argv: &[&str]) -> SpeechSpeakRunCommand {
        Cli::try_parse_from([&["tts"], argv].concat()).unwrap().run
    }

    /// Without `--out` or `--play`, the speech has nowhere to go: the
    /// flags' fault, blamed on the user.
    #[test]
    fn test_needs_a_destination() {
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .message_contains("--out")
            .assert_err(&cli(&["hi"]).run());
    }

    /// The request carries the flags: the voice (named, described, or the
    /// model's), the language and instruction, the seed, the sampling and the
    /// take length; the text joins its words.
    #[test]
    fn test_request() {
        let run = cli(&[
            "-o",
            "out.wav",
            "--voice",
            "Ryan",
            "--language",
            "english",
            "--instruct",
            "slowly",
            "--temperature",
            "0.5",
            "--top-k",
            "40",
            "--max-seconds",
            "9",
            "Hello",
            "there.",
        ]);
        assert_eq!(run.read_text().unwrap(), "Hello there.");
        let request = run.request("Hello there.".into(), 3);
        assert_eq!(request.voice, TtsVoiceChoice::Stock("Ryan".into()));
        assert_eq!(request.language.as_deref(), Some("english"));
        assert_eq!(request.instruction.as_deref(), Some("slowly"));
        assert_eq!(request.seed, Some(3));
        assert_eq!(request.max_seconds, Some(9.0));
        assert_eq!(request.sampling.temperature, Some(0.5));
        assert_eq!(request.sampling.top_k, Some(40));
        assert_eq!(request.sampling.top_p, None, "the release's");

        let described = cli(&["-o", "o.wav", "--describe", "a calm voice", "Hi"]);
        assert_eq!(
            described.request("Hi".into(), 1).voice,
            TtsVoiceChoice::Described("a calm voice".into())
        );
        let default = cli(&["-o", "o.wav", "Hi"]).request("Hi".into(), 1);
        assert_eq!(default.voice, TtsVoiceChoice::Default);
        assert_eq!(default.language, None);
        assert!(Cli::try_parse_from(["tts", "--voice", "a", "--describe", "b", "x"]).is_err());
    }

    /// The driver's config: each family's release normalization by default
    /// (or `release`), specs in order otherwise; splitting unless
    /// `--no-split`; stripping on request.
    #[test]
    fn test_driver_config() {
        let run = cli(&["-o", "o.wav", "Hi"]);
        let zonos3 = run.driver_config(TtsFamily::Zonos3).unwrap();
        assert_eq!(
            zonos3.normalization,
            TtsFamily::Zonos3.release_normalization()
        );
        assert!(zonos3.split && !zonos3.strip_instruction);
        assert_eq!(
            run.driver_config(TtsFamily::Qwen3Tts)
                .unwrap()
                .normalization,
            TextNormalizationConfig::None
        );
        let release = cli(&["-o", "o.wav", "--normalize", "release", "Hi"]);
        assert_eq!(
            release
                .driver_config(TtsFamily::Qwen3Tts)
                .unwrap()
                .normalization,
            TextNormalizationConfig::None
        );

        let run = cli(&[
            "-o",
            "o.wav",
            "--normalize",
            "collapse-line-breaks",
            "--normalize",
            "transcript",
            "--no-split",
            "--strip-instruction",
            "Hi",
        ]);
        let config = run.driver_config(TtsFamily::Qwen3Tts).unwrap();
        assert_eq!(
            config.normalization,
            TextNormalizationConfig::parse_specs(["collapse-line-breaks", "transcript"]).unwrap()
        );
        assert!(!config.split && config.strip_instruction);
        let bad = cli(&["-o", "o.wav", "--normalize", "no-such", "Hi"]);
        assert!(bad.driver_config(TtsFamily::Zonos3).is_err());
    }

    /// A voice file or a reference stands in for `--voice`; `--voice-dir`
    /// goes with it.
    #[test]
    fn test_voice_flags() {
        let run = cli(&["-o", "o.wav", "--voice", "Ada", "--voice-dir", "v", "Hi"]);
        assert_eq!(run.voice_dir, Some(PathBuf::from("v")));
        let file = cli(&["-o", "o.wav", "--voice-file", "a.voice.safetensors", "Hi"]);
        assert_eq!(file.voice_file, Some(PathBuf::from("a.voice.safetensors")));
        for bad in [
            ["--voice", "a", "--voice-file", "f"],
            ["--voice", "a", "--voice-reference", "s"],
            ["--voice-file", "f", "--voice-reference", "s"],
            ["--describe", "x", "--voice-reference", "s"],
        ] {
            let argv = [&["tts", "-o", "o.wav"], &bad[..], &["Hi"]].concat();
            assert!(Cli::try_parse_from(argv).is_err(), "{bad:?}");
        }
    }

    /// The model's behaviour is its policy, set by a patch (`--patch
    /// '{speaker_mode: Embedding}'`), not a flag of its own: the flags that
    /// set it are refused. The code predictor's sampling is a
    /// flag, beside the talker's.
    #[test]
    fn test_policy_is_the_models() {
        for flag in [
            "--condition",
            "--silence-prefill-frames",
            "--speaker-mode",
            "--placement",
        ] {
            assert!(
                Cli::try_parse_from(["tts", "-o", "o.wav", flag, "1", "Hi"]).is_err(),
                "{flag}"
            );
        }
        let run = cli(&[
            "-o",
            "o.wav",
            "--predictor-top-k",
            "20",
            "--seed",
            "4",
            "Hi",
        ]);
        assert_eq!(run.family_args.predictor.predictor_top_k, Some(20));
        assert_eq!(run.sampling.seed, Some(4));
    }

    /// `--tone` is the request's instruction, the release's words for it
    /// (`normal`, none); it stands in for `--instruct`, never beside it.
    /// Caramel's flow flags parse beside the rest.
    #[test]
    fn test_tone_and_flow() {
        let happy = cli(&["-o", "o.wav", "--tone", "happy", "Hi"]);
        assert_eq!(
            happy.request("Hi".into(), 1).instruction.as_deref(),
            Some("warm, smiling, cheerful tone")
        );
        let normal = cli(&["-o", "o.wav", "--tone", "normal", "Hi"]);
        assert_eq!(normal.request("Hi".into(), 1).instruction, None);
        assert!(
            Cli::try_parse_from([
                "tts",
                "-o",
                "o.wav",
                "--tone",
                "happy",
                "--instruct",
                "calm",
                "Hi"
            ])
            .is_err()
        );

        let run = cli(&[
            "-o",
            "o.wav",
            "--flow-steps",
            "7",
            "--guidance-schedule",
            "flat125",
            "--stream",
            "--first-chunk",
            "2",
            "--max-chunk",
            "2",
            "Hi",
        ]);
        assert_eq!(run.family_args.flow.flow_steps, Some(7));
        assert_eq!(
            run.family_args.flow.guidance_schedule.as_deref(),
            Some("flat125")
        );
        assert_eq!((run.first_chunk, run.max_chunk), (2, 2));
        assert!(Cli::try_parse_from(["tts", "-o", "o.wav", "--flow-steps", "1", "Hi"]).is_err());
    }

    /// Caramel's driver speaks the text as typed, by default and as
    /// `release`.
    #[test]
    fn test_caramel_driver_config() {
        for argv in [
            &["-o", "o.wav", "Hi"][..],
            &["-o", "o.wav", "--normalize", "release", "Hi"],
        ] {
            assert_eq!(
                cli(argv)
                    .driver_config(TtsFamily::Caramel)
                    .unwrap()
                    .normalization,
                TextNormalizationConfig::None
            );
        }
    }

    /// The release's mastering by default (or `release`), as normalization
    /// is: Caramel's chain, none for ZONOS3 and Qwen3-TTS; `none` masters
    /// nothing.
    #[test]
    fn test_master() {
        for argv in [
            &["-o", "o.wav", "Hi"][..],
            &["-o", "o.wav", "--master", "release", "Hi"],
        ] {
            let run = cli(argv);
            for family in TtsFamily::ALL {
                assert_eq!(
                    run.driver_config(family).unwrap().master,
                    family.release_master(),
                    "{argv:?} {}",
                    family.name()
                );
            }
            assert!(
                run.driver_config(TtsFamily::Caramel)
                    .unwrap()
                    .master
                    .is_some()
            );
        }
        let none = cli(&["-o", "o.wav", "--master", "none", "Hi"]);
        for family in TtsFamily::ALL {
            assert_eq!(none.driver_config(family).unwrap().master, None);
        }
        assert!(Cli::try_parse_from(["tts", "-o", "o.wav", "--master", "loud", "Hi"]).is_err());
    }

    /// A stream is not mastered: by default the release's chain is still
    /// the driver's (its stream notes the skip), `--master none` is
    /// accepted, and `--master release` is refused, the user's to fix.
    #[test]
    fn test_master_with_stream() {
        let default = cli(&["-o", "o.wav", "--stream", "Hi"]);
        assert_eq!(
            default.driver_config(TtsFamily::Caramel).unwrap().master,
            TtsFamily::Caramel.release_master()
        );
        let none = cli(&["-o", "o.wav", "--stream", "--master", "none", "Hi"]);
        assert_eq!(none.driver_config(TtsFamily::Caramel).unwrap().master, None);
        let release = cli(&["-o", "o.wav", "--stream", "--master", "release", "Hi"]);
        for family in TtsFamily::ALL {
            ErrorMatcher::constraint()
                .blame(BunsenBlame::User)
                .message_contains("--master release")
                .assert_err(&release.driver_config(family));
        }
    }

    /// A stream speaks each take's first candidate: `--best-of` over 1 is
    /// refused with `--stream`, the user's to fix; `--best-of 1` and the
    /// default stream. Without `--stream`, `--best-of` parses into the
    /// caramel flags.
    #[test]
    fn test_best_of_with_stream() {
        let run = cli(&["-o", "o.wav", "--best-of", "2", "Hi"]);
        assert_eq!(run.family_args.flow.best_of, Some(2));
        run.driver_config(TtsFamily::Caramel).unwrap();
        for argv in [
            &["-o", "o.wav", "--stream", "Hi"][..],
            &["-o", "o.wav", "--stream", "--best-of", "1", "Hi"],
        ] {
            cli(argv).driver_config(TtsFamily::Caramel).unwrap();
        }
        let streamed = cli(&["-o", "o.wav", "--stream", "--best-of", "4", "Hi"]);
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .message_contains("--best-of 4")
            .assert_err(&streamed.driver_config(TtsFamily::Caramel));
    }

    #[test]
    fn test_clock_seed() {
        assert!(clock_seed() < 1 << 31);
    }
}
