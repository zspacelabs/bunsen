//! Transcribing with Qwen3-ASR: the construct through a stream driver.
use std::sync::Arc;

use bunsen::{
    errors::{
        BunsenBlame,
        BunsenResult,
        ResultContext,
    },
    kits::speech::asr::{
        driver::TranscriptSegment,
        qwen3_asr::{
            Qwen3AsrConstruct,
            driver::{
                Qwen3AsrEngine,
                Qwen3AsrStreamDriver,
            },
        },
    },
};

use crate::speech::transcribe::{
    Emission,
    Segment,
    Transcript,
    segment_speaker,
    speaker_turns,
    stream,
};

/// The driver for `construct` under its policy and `emission`.
///
/// # Errors
/// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
/// if the policy's `window_seconds` is under one frame or over
/// the construct's [`max_window`](Qwen3AsrConstruct::max_window); as the driver
/// and the VAD.
pub fn driver(
    construct: Arc<Qwen3AsrConstruct>,
    emission: Emission,
) -> BunsenResult<Qwen3AsrStreamDriver> {
    let engine = Qwen3AsrEngine::try_new(construct)
        .context("the model policy's window_seconds")
        .blame_passed(BunsenBlame::User)?;
    let driver = Qwen3AsrStreamDriver::try_new(engine, emission.into())?;
    Ok(driver)
}

/// Transcribes one recording through `driver`.
pub fn transcribe(
    driver: &Qwen3AsrStreamDriver,
    samples: &[f32],
    chunk: usize,
) -> BunsenResult<(Transcript, Vec<TranscriptSegment>)> {
    let (segments, ctx) = stream::stream(driver, samples, chunk)?;
    let transcript = Transcript {
        text: stream::join_text(&segments),
        turns: driver.speakers().map(|_| speaker_turns(&segments)),
        language: ctx.language().map(String::from),
        words: None,
        // A committed span each: a window, cut quiet when it was full.
        segments: Some(
            segments
                .iter()
                .map(|s| Segment {
                    start: s.start,
                    end: s.end,
                    text: s.text.as_deref().unwrap_or("").trim().to_string(),
                    tokens: s.tokens.clone(),
                    speaker: segment_speaker(s),
                })
                .collect(),
        ),
    };
    Ok((transcript, segments))
}
