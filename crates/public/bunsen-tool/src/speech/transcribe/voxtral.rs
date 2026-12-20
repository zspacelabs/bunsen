//! Transcribing with Voxtral Realtime: the construct through a stream driver.
use std::sync::Arc;

use bunsen::{
    errors::{
        BunsenBlame,
        BunsenResult,
        ResultContext,
    },
    kits::speech::asr::{
        driver::TranscriptSegment,
        voxtral::{
            VoxtralConstruct,
            driver::{
                VoxtralEngine,
                VoxtralStreamDriver,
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
/// if the policy's `window_seconds` is under one decoder position; as the
/// driver and the VAD. The policy's `delay_ms` was applied when the model
/// loaded.
pub fn driver(
    construct: Arc<VoxtralConstruct>,
    emission: Emission,
) -> BunsenResult<VoxtralStreamDriver> {
    log::info!(
        "voxtral: delay {} ms",
        construct.layout.delay_positions() * construct.layout.config().position_ms
    );
    let engine = VoxtralEngine::try_new(construct)
        .context("the model policy's window_seconds")
        .blame_passed(BunsenBlame::User)?;
    let driver = VoxtralStreamDriver::try_new(engine, emission.into())?;
    Ok(driver)
}

/// Transcribes one recording through `driver`: each committed segment is a
/// word.
pub fn transcribe(
    driver: &VoxtralStreamDriver,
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
