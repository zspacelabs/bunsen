//! `speech diarize run`.

use std::{
    path::PathBuf,
    time::Instant,
};

use bunsen::{
    errors::BunsenResult,
    kits::speech::diarization::RttmSegment,
    support::audio::load_audio_mono_sr,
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
        JsonDiarization,
        JsonTurn,
        speaker_totals,
        text_line,
    },
};
use crate::{
    speech::{
        SpeechFormat,
        diarize::SpeechDiarizeTask,
        transcribe::recording_id,
    },
    support::ModelTask,
};

/// Diarizes audio files: each one's speaker turns, as lines of
/// `{start} {end} speaker_{k}` (seconds), RTTM, or JSON.
///
/// Each file is decoded at the model's rate (16 kHz, mono) and streamed
/// through the diarizer at its `latency` preset; speakers are numbered in the
/// order they first speak. The model's info card, and after each file how
/// long it took, are logged at `INFO` (`-v`).
#[derive(clap::Args, Debug)]
#[command(after_long_help = run_model_help(<SpeechDiarizeTask as ModelTask>::EXAMPLES))]
pub struct SpeechDiarizeRunCommand {
    #[clap(flatten)]
    pub run: ModelRunArgs,

    #[clap(flatten)]
    pub diarizer: DiarizerArgs,

    #[clap(flatten)]
    pub output: DiarizeOutputArgs,

    /// The audio files.
    #[arg(required = true)]
    pub files: Vec<PathBuf>,
}

impl SpeechDiarizeRunCommand {
    pub fn run(&self) -> BunsenResult<()> {
        self.run
            .try_init_logging(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))?;
        if self.diarizer.answer_early(&self.run)? {
            return Ok(());
        }
        let construct = self.diarizer.load(&self.run.open()?)?;
        let streaming = construct.streaming()?;
        let filter = construct.turns().clone();
        let rate = construct.sample_rate();

        for path in &self.files {
            let samples = load_audio_mono_sr(path, rate)?;
            let t0 = Instant::now();
            let turns = construct.diarize(&samples, streaming.clone(), &filter)?;
            let elapsed = t0.elapsed();

            match self.output.format {
                SpeechFormat::Json => {
                    let json = JsonDiarization {
                        file: path.display().to_string(),
                        turns: turns.iter().map(JsonTurn::from).collect(),
                        speakers: speaker_totals(&turns),
                    };
                    println!(
                        "{}",
                        serde_json::to_string(&json).expect("a diarization serializes")
                    );
                }
                SpeechFormat::Rttm => {
                    let id = recording_id(path);
                    for turn in &turns {
                        println!("{}", RttmSegment::from_turn(&id, turn));
                    }
                }
                SpeechFormat::Text => {
                    if self.files.len() > 1 {
                        println!("{}:", path.display());
                    }
                    for turn in &turns {
                        println!("{}", text_line(turn));
                    }
                }
            }

            let seconds = samples.len() as f64 / rate as f64;
            log::info!(
                "{}: {seconds:.1} s of audio in {elapsed:.2?} ({:.1}x realtime)",
                path.display(),
                seconds / elapsed.as_secs_f64()
            );
        }
        Ok(())
    }
}
