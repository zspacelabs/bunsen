//! `speech diarize live`.

use bunsen::{
    errors::BunsenResult,
    kits::speech::diarization::{
        RttmSegment,
        SpeakerActivityModel,
        SpeakerActivityStream,
        SpeakerTurn,
    },
};
use bunsen_app::{
    choose::run_model_help,
    logging::{
        LevelFilter,
        LogPolicy,
    },
    run::ModelRunArgs,
};

use super::{
    DiarizeOutputArgs,
    DiarizerArgs,
    support::{
        JsonTurn,
        text_line,
    },
};
use crate::{
    speech::{
        SpeechFormat,
        diarize::SpeechDiarizeTask,
    },
    support::{
        CaptureArgs,
        ModelTask,
    },
};

/// Diarizes the microphone: each speaker turn printed as it closes, as a
/// text line, an RTTM line (recording id `live`), or a JSON object.
///
/// Times are seconds from the start of capture. The input device is opened
/// as `<family> live` opens it; Ctrl-C, or `--seconds`, ends the stream
/// cleanly, closing the turns still open.
#[derive(clap::Args, Debug)]
#[command(after_long_help = run_model_help(<SpeechDiarizeTask as ModelTask>::EXAMPLES))]
pub struct SpeechDiarizeLiveCommand {
    #[clap(flatten)]
    pub run: ModelRunArgs,

    #[clap(flatten)]
    pub diarizer: DiarizerArgs,

    #[clap(flatten)]
    pub output: DiarizeOutputArgs,

    /// Milliseconds of audio per push.
    #[arg(long, default_value_t = 250)]
    pub chunk_ms: usize,

    #[clap(flatten)]
    pub capture: CaptureArgs,
}

impl SpeechDiarizeLiveCommand {
    pub fn run(&self) -> BunsenResult<()> {
        self.run
            .try_init_logging(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))?;
        if self.diarizer.answer_early(&self.run)? {
            return Ok(());
        }
        let capture = self.capture.open()?;
        let construct = self.diarizer.load(&self.run.open()?)?;
        let diarizer = construct.diarizer(construct.streaming()?)?;
        let rate = construct.sample_rate();
        let frame_seconds = SpeakerActivityModel::frame_samples(&diarizer) as f64 / rate as f64;
        let mut filter = construct
            .turns()
            .init(diarizer.max_speakers(), frame_seconds);
        let mut stream = diarizer.stream()?;
        let chunk = (rate * self.chunk_ms / 1000).max(1);

        let print = |turns: Vec<SpeakerTurn>| {
            for turn in &turns {
                match self.output.format {
                    SpeechFormat::Json => println!(
                        "{}",
                        serde_json::to_string(&JsonTurn::from(turn)).expect("a turn serializes")
                    ),
                    SpeechFormat::Rttm => println!("{}", RttmSegment::from_turn("live", turn)),
                    SpeechFormat::Text => println!("{}", text_line(turn)),
                }
            }
        };
        capture.run(rate, chunk, |samples, _time| {
            let activity = stream.push(samples)?;
            print(filter.push(&activity.probs));
            Ok(())
        })?;
        let activity = stream.finish()?;
        print(filter.push(&activity.probs));
        print(filter.finish());
        Ok(())
    }
}
