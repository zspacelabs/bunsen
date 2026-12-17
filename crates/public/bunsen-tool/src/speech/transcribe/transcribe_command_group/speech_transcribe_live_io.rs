//! [`AsrLiveIo`]: what `speech transcribe live` listens to and runs on.

use bunsen::{
    data::resources::ResourceCache,
    errors::{
        BunsenBlame,
        BunsenResult,
        ResultContext,
    },
    kits::speech::asr::driver::{
        TranscriptEvent,
        TranscriptSegment,
    },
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
            Stream,
            Streaming,
            publish::{
                Clock,
                Event,
                PublishArgs,
                Publisher,
                statements,
            },
            whisper::WhisperFlags,
        },
    },
    support::{
        CaptureArgs,
        log_build,
    },
};

/// What `speech transcribe live` listens to and runs on, whichever model it
/// runs.
#[derive(clap::Args, Debug)]
pub struct AsrLiveIo {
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

    #[clap(flatten)]
    pub capture: CaptureArgs,
}

impl AsrLiveIo {
    /// Logs as `-v`/`-q` say, warnings by default.
    pub fn try_init_logging(&self) -> BunsenResult<()> {
        self.logging
            .try_init(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))
    }

    /// Transcribes the microphone with `model` of `family` (`whisper`'s flags
    /// for Whisper), streamed as `streaming` says.
    pub fn run(
        &self,
        family: AsrFamily,
        model: &str,
        whisper: &WhisperFlags,
        streaming: &Streaming,
    ) -> BunsenResult<()> {
        let capture = self.capture.open()?;
        // The targets open first: a bad config, or a broker, fails before
        // the model loads. The wall clock's origin is set at the first push.
        let mut publisher = self
            .publish
            .try_init(Clock::wall_now(), self.speakers.diarize.is_some())?;

        let device = self.device.open()?;
        // The options come from the command line.
        let cache = ResourceCache::try_new(whisper.cache_options(self.cache.options()))
            .blame_passed(BunsenBlame::User)?;
        let policy = self.precision.load_policy();
        let (loaded, build) = family.load(model, whisper, &cache, &device, policy)?;
        log_build(model, &build);
        eprintln!("# {build}");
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
        log::debug!(
            "push: {chunk} samples ({:.0} ms)",
            chunk as f64 * 1000.0 / rate as f64
        );

        let mut stream = driver.open()?;
        let mut reporter = Reporter { announced: false };
        let mut anchored = false;
        capture.run(rate, chunk, |samples, time| {
            if !anchored {
                // The first push's last sample was captured about now.
                let past = time.unwrap_or(0.0) + samples.len() as f64 / rate as f64;
                publisher.set_clock(Clock::wall_since(past));
                anchored = true;
            }
            let events = push(&mut stream, samples, time)?;
            reporter.report(&stream, &events, &mut publisher)
        })?;
        let events = stream.end_read()?;
        reporter.report(&stream, &events, &mut publisher)?;
        log::info!("{} samples pushed", stream.samples_seen());
        publisher.finish()
    }
}

/// Pushes `samples` as one block, anchored at `time` when the host gave
/// one.
fn push(
    stream: &mut Stream,
    samples: &[f32],
    time: Option<f64>,
) -> BunsenResult<Vec<TranscriptEvent>> {
    log::trace!(
        "push: {} samples{}",
        samples.len(),
        time.map(|t| format!(" captured at {t:.3} s"))
            .unwrap_or_default()
    );
    match time {
        Some(time) => stream.anchor_write_read(time, samples),
        None => stream.write_read(samples),
    }
}

/// Publishes what a stream emits: each decode's committed segments as its
/// statements (one per run of a speaker), then its latest draft; and logs
/// the language once the model names one.
struct Reporter {
    announced: bool,
}

impl Reporter {
    fn report(
        &mut self,
        stream: &Stream,
        events: &[TranscriptEvent],
        publisher: &mut Publisher,
    ) -> BunsenResult<()> {
        if !self.announced
            && let Some(language) = stream.language()
        {
            log::info!("language: {language}");
            self.announced = true;
        }
        let committed: Vec<TranscriptSegment> = events
            .iter()
            .filter(|e| e.is_committed())
            .map(|e| e.segment().clone())
            .collect();
        if let (Some(first), Some(last)) = (committed.first(), committed.last()) {
            log::debug!("[{:>8.2} --> {:>8.2}]", first.start, last.end);
        }
        for statement in statements(&committed) {
            publisher.push(&Event::Statement {
                file: None,
                statement: &statement,
            })?;
        }
        if let Some(draft) = events.iter().rev().find(|e| !e.is_committed()) {
            let segment = draft.segment();
            publisher.push(&Event::Draft {
                start: segment.start,
                end: segment.end,
                text: segment.text.as_deref().unwrap_or(""),
            })?;
        }
        Ok(())
    }
}
