//! Transcribing with Parakeet: the construct through a stream driver.
use std::sync::Arc;

use bunsen::{
    errors::{
        BunsenBlame,
        BunsenResult,
        ResultContext,
    },
    kits::speech::asr::{
        driver::TranscriptSegment,
        parakeet::{
            ParakeetConstruct,
            driver::{
                ParakeetEngine,
                ParakeetStreamDriver,
            },
        },
    },
};

use crate::speech::transcribe::{
    Emission,
    Transcript,
    Word,
    millis,
    segment_speaker,
    speaker_turns,
    stream,
};

/// The driver for `construct` under its policy and `emission`.
///
/// # Errors
/// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
/// if the policy's `window_seconds` is under one encoder frame; as the driver
/// and the VAD.
pub fn driver(
    construct: Arc<ParakeetConstruct>,
    emission: Emission,
) -> BunsenResult<ParakeetStreamDriver> {
    let engine = ParakeetEngine::try_new(construct)
        .context("the model policy's window_seconds")
        .blame_passed(BunsenBlame::User)?;
    let driver = ParakeetStreamDriver::try_new(engine, emission.into())?;
    Ok(driver)
}

/// Transcribes one recording through `driver`: each committed segment is a
/// word.
pub fn transcribe(
    driver: &ParakeetStreamDriver,
    samples: &[f32],
    chunk: usize,
) -> BunsenResult<(Transcript, Vec<TranscriptSegment>)> {
    let (segments, _) = stream::stream(driver, samples, chunk)?;
    let words = segments
        .iter()
        .filter_map(|s| {
            let text = s.text.as_deref()?.trim();
            (!text.is_empty()).then(|| Word {
                word: text.to_string(),
                start: millis(s.start),
                end: millis(s.end),
                tokens: s.tokens.clone(),
                speaker: segment_speaker(s),
            })
        })
        .collect();
    let transcript = Transcript {
        text: stream::join_text(&segments),
        turns: driver.speakers().map(|_| speaker_turns(&segments)),
        language: None,
        words: Some(words),
        segments: None,
    };
    Ok((transcript, segments))
}
