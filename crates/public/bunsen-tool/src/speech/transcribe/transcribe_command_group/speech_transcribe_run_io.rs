//! [`AsrTranscribeIo`]: what `speech transcribe run` reads and prints.

use std::{
    path::PathBuf,
    time::{
        Duration,
        Instant,
    },
};

use bunsen::{
    data::resources::ResourceCache,
    errors::{
        BunsenBlame,
        BunsenResult,
        ResultContext,
    },
    support::audio::load_audio_mono_sr,
};
use bunsen_app::{
    cache::WeightsCacheArgs,
    device::BackendArgs,
    logging::{
        LevelFilter,
        LogArgs,
        LogPolicy,
    },
    precision::MinPrecisionArgs,
};

use crate::{
    speech::{
        diarize::SpeakerArgs,
        transcribe::{
            AsrFamily,
            Driver,
            Stamp,
            Streaming,
            publish::{
                Clock,
                Event,
                PublishArgs,
                statements,
            },
            whisper::WhisperFlags,
        },
    },
    support::log_build,
};

/// What `speech transcribe run` reads and prints, whichever model it runs.
#[derive(clap::Args, Debug)]
pub struct AsrTranscribeIo {
    #[clap(flatten)]
    pub logging: LogArgs,

    #[clap(flatten)]
    pub cache: WeightsCacheArgs,

    #[clap(flatten)]
    pub device: BackendArgs,

    /// The narrowest float the models' weights are placed in.
    #[clap(flatten)]
    pub precision: MinPrecisionArgs,

    #[clap(flatten)]
    pub publish: PublishArgs,

    #[clap(flatten)]
    pub speakers: SpeakerArgs,

    /// The audio files.
    #[arg(required = true)]
    pub files: Vec<PathBuf>,
}

impl AsrTranscribeIo {
    /// Logs as `-v`/`-q` say, warnings by default.
    pub fn try_init_logging(&self) -> BunsenResult<()> {
        self.logging
            .try_init(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))
    }

    /// Transcribes the files with `model` of `family` (`whisper`'s flags for
    /// Whisper), streamed
    /// as `streaming` says, publishing each file's statements, then its
    /// transcript with `stamp`, what chose them.
    pub fn run(
        &self,
        family: AsrFamily,
        model: &str,
        whisper: &WhisperFlags,
        streaming: &Streaming,
        stamp: Option<&Stamp>,
    ) -> BunsenResult<()> {
        // The targets open first: a bad config, or a broker, fails before
        // the model loads.
        let mut publisher = self
            .publish
            .try_init(Clock::Offset, self.speakers.diarize.is_some())?;
        let device = self.device.open()?;
        // The options come from the command line.
        let cache = ResourceCache::try_new(whisper.cache_options(self.cache.options()))
            .blame_passed(BunsenBlame::User)?;
        let policy = self.precision.load_policy();
        let (loaded, build) = family.load(model, whisper, &cache, &device, policy)?;
        log_build(model, &build);
        let speakers = self.speakers.diarizer(&cache, &device, policy)?;

        let driver = Driver::build(
            loaded,
            streaming.emission,
            streaming.vad.as_deref(),
            speakers,
            &cache,
            &device,
            policy,
        )?;
        let rate = driver.sample_rate();
        let chunk = driver.push_samples(streaming.chunk_ms);

        let (mut audio, mut busy) = (0.0, Duration::ZERO);
        for path in &self.files {
            let samples = load_audio_mono_sr(path, rate)?;
            let t0 = Instant::now();
            let (transcript, segments) = driver.transcribe(&samples, chunk)?;
            let elapsed = t0.elapsed();

            let file = path.display().to_string();
            for statement in statements(&segments) {
                publisher.push(&Event::Statement {
                    file: Some(&file),
                    statement: &statement,
                })?;
            }
            publisher.push(&Event::Transcript {
                file: &file,
                stamp,
                transcript: &transcript,
            })?;

            let seconds = samples.len() as f64 / rate as f64;
            log::info!(
                "{}: {seconds:.1} s of audio in {elapsed:.2?} ({:.1}x realtime)",
                path.display(),
                seconds / elapsed.as_secs_f64()
            );
            audio += seconds;
            busy += elapsed;
        }
        if self.files.len() > 1 {
            log::info!(
                "{} files: {audio:.1} s of audio in {busy:.2?} ({:.1}x realtime)",
                self.files.len(),
                audio / busy.as_secs_f64()
            );
        }
        publisher.finish()
    }
}
