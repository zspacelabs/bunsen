//! Transcribing with Whisper: the construct through a stream driver.
use std::{
    path::{
        Path,
        PathBuf,
    },
    sync::Arc,
};

use bunsen::{
    data::{
        builds::DeferredBuild,
        resources::{
            ResourceCache,
            ResourceCacheOptions,
            ResourceSet,
        },
    },
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenResult,
        ResultContext,
    },
    kits::speech::asr::{
        driver::TranscriptSegment,
        whisper::{
            WhisperConstruct,
            driver::{
                WhisperEngineConfig,
                WhisperStreamDriver,
            },
            pretrained::{
                CHECKPOINT,
                OPENAI_LOCAL_DIR,
                VOCABULARY,
                WhisperConstructConfig,
                default_whisper_factory,
            },
        },
    },
};
use burn::tensor::Device;

use crate::speech::transcribe::{
    AsrFamily,
    Emission,
    Segment,
    Transcript,
    segment_speaker,
    speaker_turns,
    stream,
};

/// Whisper's own transcription flags: paths, not policy. The policy is the
/// model's, its presets and patch resolved
/// (`--model 'openai/small[translate]{beam_size: 1}'`).
#[derive(clap::Args, Clone, Debug, Default)]
#[command(next_help_heading = "Whisper")]
pub struct WhisperFlags {
    /// A vocabulary file, in place of the one the checkpoint's layout selects.
    ///
    /// For example `multilingual.tiktoken` or `gpt2.tiktoken`; trusted as
    /// given.
    #[arg(long)]
    pub vocab: Option<PathBuf>,

    /// `openai-whisper`'s download cache, whose files are used in place.
    ///
    /// `~/.cache/whisper` when omitted.
    #[arg(long)]
    pub upstream_cache_dir: Option<PathBuf>,
}

impl WhisperFlags {
    /// These flags for a model of `family`: Whisper's own, so an error on
    /// another family's model when any is given.
    ///
    /// # Errors
    /// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
    /// when `family` is not Whisper and `--vocab` or `--upstream-cache-dir` is
    /// given.
    pub fn check_family(
        &self,
        family: AsrFamily,
    ) -> BunsenResult<()> {
        let given: Vec<&str> = [
            (self.vocab.is_some(), "--vocab"),
            (self.upstream_cache_dir.is_some(), "--upstream-cache-dir"),
        ]
        .into_iter()
        .filter_map(|(given, flag)| given.then_some(flag))
        .collect();
        if family == AsrFamily::Whisper || given.is_empty() {
            return Ok(());
        }
        Err(BunsenError::constraint(format!(
            "{} {} Whisper's, and the model is a {} model",
            given.join(" and "),
            if given.len() == 1 { "is" } else { "are" },
            family.name()
        ))
        .with_blame(BunsenBlame::User))
    }

    /// `options`, with `--upstream-cache-dir` as `openai-whisper`'s cache.
    pub fn cache_options(
        &self,
        options: ResourceCacheOptions,
    ) -> ResourceCacheOptions {
        match &self.upstream_cache_dir {
            Some(dir) => options.with_local_dir(OPENAI_LOCAL_DIR, dir.clone()),
            None => options,
        }
    }
}

/// What `--model` names: a checkpoint on disk, as a one-resource set under
/// [`CHECKPOINT`] (its vocabulary the one its layout selects), or a row of
/// the Whisper factory; `--vocab` over either.
///
/// # Errors
/// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
/// when the factory does not have the name, or the map cannot take the
/// vocabulary: `spec` and `--vocab` come from the command line.
pub fn resolve(
    spec: &str,
    flags: Option<&WhisperFlags>,
    cache: &ResourceCache,
) -> BunsenResult<DeferredBuild<WhisperConstructConfig>> {
    let path = Path::new(spec);
    let mut model = if path.is_file() {
        DeferredBuild::from_resource_set(ResourceSet::given(spec, CHECKPOINT, path))
            .blame_passed(BunsenBlame::User)?
    } else {
        default_whisper_factory()
            .resolve(spec, cache)
            .blame_passed(BunsenBlame::User)?
    };
    if let Some(vocab) = flags.and_then(|f| f.vocab.as_ref()) {
        model = model
            .try_with_overlay(ResourceSet::given("--vocab", VOCABULARY, vocab))
            .blame_passed(BunsenBlame::User)?;
    }
    Ok(model)
}

/// The driver for `construct` under its policy and `emission`.
pub fn driver(
    construct: Arc<WhisperConstruct>,
    emission: Emission,
    device: &Device,
) -> BunsenResult<WhisperStreamDriver> {
    // The model's policy, its presets and patch resolved; an English-only
    // checkpoint is told no language.
    let mut policy = construct.policy.clone();
    if !construct.layout.ids().is_multilingual()
        && let Some(language) = policy.language.take()
    {
        log::warn!("English-only checkpoint: language {language} does not apply");
    }
    // The settings come from the command line.
    let engine = WhisperEngineConfig::new()
        .with_policy(&policy)
        .try_init(construct, device)
        .blame_passed(BunsenBlame::User)?;
    bunsen::kits::speech::asr::driver::AsrStreamDriver::try_new(engine, emission.into())
        .blame_passed(BunsenBlame::User)
}

/// Transcribes one recording through `driver`.
pub fn transcribe(
    driver: &WhisperStreamDriver,
    samples: &[f32],
    chunk: usize,
) -> BunsenResult<(Transcript, Vec<TranscriptSegment>)> {
    let (committed, ctx) = stream::stream(driver, samples, chunk)?;
    let segments = committed
        .iter()
        .map(|s| Segment {
            start: s.start,
            end: s.end,
            text: s.text.as_deref().unwrap_or("").trim().to_string(),
            tokens: s.tokens.clone(),
            speaker: segment_speaker(s),
        })
        .collect();
    let transcript = Transcript {
        text: stream::join_text(&committed),
        turns: driver.speakers().map(|_| speaker_turns(&committed)),
        language: ctx.language().map(String::from),
        words: None,
        segments: Some(segments),
    };
    Ok((transcript, committed))
}
