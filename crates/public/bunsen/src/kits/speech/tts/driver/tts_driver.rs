//! [`TtsDriver`]: a request through its stages and an engine, to speech.

use alloc::{
    boxed::Box,
    string::String,
    sync::Arc,
    vec,
    vec::Vec,
};
use core::fmt::Debug;

use burn::config::Config;

use super::{
    StripInstruction,
    TtsAudioStage,
    TtsCapabilities,
    TtsChunkPolicy,
    TtsEngine,
    TtsRequest,
    TtsRequestStage,
    TtsSpeechStream,
    TtsStageNote,
    TtsTakeInfo,
    TtsTakeRequest,
    TtsTextStage,
    TtsVoiceInfo,
    TtsVoicePrint,
    TtsVoiceReference,
    stream::{
        TtsWholeSpeechStream,
        driver_speech_stream,
    },
    tts_split_text,
};
use crate::{
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::support::text::{
        MarkupPassthrough,
        TextNormalizationConfig,
        TextNormalizer,
    },
};

/// Config for [`TtsDriver`]: what the driver does to a request before its
/// engine sees it.
#[derive(Config, Debug)]
pub struct TtsDriverConfig {
    /// How a request's text is normalized. A model's release has its own
    /// (ZONOS3's
    /// [`zonos3_release_normalization`](crate::kits::speech::tts::zonos3::driver::zonos3_release_normalization));
    /// the default is the text as typed.
    #[config(default = "TextNormalizationConfig::None")]
    pub normalization: TextNormalizationConfig,

    /// Whether a request's instruction is dropped, with a note, rather than
    /// refused by an engine that takes none. An engine that takes one is
    /// still given none.
    #[config(default = false)]
    pub strip_instruction: bool,

    /// Whether a long text is spoken as several takes
    /// ([`tts_split_text`]), each at most
    /// [`max_take_chars`](Self::max_take_chars) (or the engine's
    /// [limit](TtsEngine::max_take_chars), if lower); else one take, however
    /// long.
    #[config(default = true)]
    pub split: bool,

    /// The most characters a take speaks, after normalization, a declared
    /// tag counting its characters: about 20 seconds of speech.
    #[config(default = 300)]
    pub max_take_chars: usize,

    /// The silence between takes, in seconds.
    #[config(default = 0.1)]
    pub take_gap_seconds: f64,

    /// The stage each take's samples go through after the engine renders
    /// them, before the takes are joined: its mastering. A model's release
    /// has its own (Caramel-2's
    /// [`caramel_release_master`](crate::kits::speech::tts::voxcpm::driver::caramel_release_master));
    /// the default is none, the takes as rendered. A stream's takes are not
    /// mastered ([`TtsDriver::stream`]).
    #[config(default = "None")]
    pub master: Option<TtsAudioStage>,
}

/// What a [`TtsDriver`] spoke.
#[derive(Clone, Debug, PartialEq)]
pub struct TtsSpeech {
    /// The samples, mono, in `[-1, 1]`.
    pub samples: Vec<f32>,

    /// Their rate, in Hz.
    pub sample_rate: u32,

    /// Each take, in order.
    pub takes: Vec<TtsTakeInfo>,

    /// What the request's stages, and the master, did worth saying (a
    /// master's note once, however many takes it was said for).
    pub notes: Vec<TtsStageNote>,
}

impl TtsSpeech {
    /// Its length, in seconds.
    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / f64::from(self.sample_rate)
    }
}

/// Text to speech, whatever the model: what a tool or a test holds, as
/// `Arc<dyn TtsSynthesizer>`. Every [`TtsDriver`] is one.
pub trait TtsSynthesizer: Debug + Send + Sync {
    /// What a request may ask of it.
    fn capabilities(&self) -> &TtsCapabilities;

    /// The output's sample rate, in Hz.
    fn sample_rate(&self) -> u32;

    /// Its stock voices.
    fn voices(&self) -> Vec<TtsVoiceInfo>;

    /// `request`, spoken.
    ///
    /// # Errors
    /// As [`TtsDriver::synthesize`].
    fn synthesize(
        &self,
        request: &TtsRequest,
    ) -> BunsenResult<TtsSpeech>;

    /// `request`, spoken as a stream of events ([`TtsSpeechStream`]),
    /// each take's final frames decoded as `chunks` groups them; joined, its
    /// audio is [`synthesize`](Self::synthesize)'s, but for a driver's
    /// master, which a stream skips with a note.
    ///
    /// The default synthesizes the request whole at the call and says it as
    /// events: a correct stream, not an early one. A [`TtsDriver`]'s is its
    /// own ([`TtsDriver::stream`]).
    ///
    /// # Errors
    /// As [`TtsDriver::stream`]; the default's as `synthesize`.
    fn stream<'a>(
        &'a self,
        request: &TtsRequest,
        chunks: TtsChunkPolicy,
    ) -> BunsenResult<Box<dyn TtsSpeechStream + 'a>> {
        chunks.check()?;
        Ok(Box::new(TtsWholeSpeechStream::new(
            self.synthesize(request)?,
        )))
    }

    /// The voice built from `reference` for this model
    /// ([`TtsEngine::build_voice`]); the default clones none.
    ///
    /// # Errors
    /// As [`TtsEngine::build_voice`].
    fn build_voice(
        &self,
        reference: &TtsVoiceReference,
        mode: Option<&str>,
    ) -> BunsenResult<TtsVoicePrint> {
        self.capabilities().clone_mode(reference, mode)?;
        Err(BunsenError::unsupported("this model clones no voices"))
    }
}

/// The TTS driver: a request through its stages (text normalization, then
/// any others), its voice and language resolved by the engine, then the
/// engine's take, rendered.
///
/// One driver serves every model: an engine ([`TtsEngine`]) supplies what
/// depends on the model, and nothing here does.
#[derive(Debug)]
pub struct TtsDriver<E: TtsEngine> {
    engine: E,
    stages: Vec<Arc<dyn TtsRequestStage>>,
    config: TtsDriverConfig,
}

impl<E: TtsEngine> TtsDriver<E> {
    /// The driver of `engine`, its stages from `config`: the text stage,
    /// then [`StripInstruction`] when it is asked for.
    ///
    /// When the engine declares inline tags
    /// ([`markup`](TtsCapabilities::markup)), the text stage's normalizer
    /// passes them through ([`MarkupPassthrough`]).
    ///
    /// # Errors
    /// The normalizer's, building it; the master's, checked at the engine's
    /// rate ([`TtsAudioStage::try_check`]);
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for takes of no
    /// characters, or a gap that is negative or not finite.
    pub fn try_new(
        engine: E,
        config: TtsDriverConfig,
    ) -> BunsenResult<Self> {
        if config.max_take_chars == 0 {
            return Err(crate::errors::ConstraintError::zero_or_empty(
                "TtsDriverConfig",
                "max_take_chars",
            )
            .into());
        }
        if !(config.take_gap_seconds.is_finite() && config.take_gap_seconds >= 0.0) {
            return Err(crate::errors::ConstraintError::out_of_range(
                "TtsDriverConfig",
                "take_gap_seconds",
                config.take_gap_seconds,
                ">= 0, finite",
            )
            .into());
        }
        if let Some(master) = &config.master {
            master.try_check(engine.sample_rate())?;
        }
        let normalizer = config.normalization.try_init()?;
        let mut stages: Vec<Arc<dyn TtsRequestStage>> =
            vec![Arc::new(Self::text_stage(&engine, normalizer))];
        if config.strip_instruction {
            stages.push(Arc::new(StripInstruction));
        }
        Ok(Self {
            engine,
            stages,
            config,
        })
    }

    /// The text stage of `normalizer`, passing `engine`'s declared tags
    /// through when it has any.
    fn text_stage(
        engine: &E,
        normalizer: Arc<dyn TextNormalizer>,
    ) -> TtsTextStage {
        let markup = &engine.capabilities().markup;
        if markup.is_empty() {
            TtsTextStage::new(normalizer)
        } else {
            TtsTextStage::new(Arc::new(MarkupPassthrough::new(markup.clone(), normalizer)))
        }
    }

    /// With `normalizer` as its text stage, in place of the config's: a
    /// normalizer bunsen does not ship, plugged in; passing the engine's
    /// declared tags through as the config's does.
    pub fn with_normalizer(
        mut self,
        normalizer: Arc<dyn TextNormalizer>,
    ) -> Self {
        self.stages[0] = Arc::new(Self::text_stage(&self.engine, normalizer));
        self
    }

    /// With `stage` run after the others.
    pub fn with_stage(
        mut self,
        stage: Arc<dyn TtsRequestStage>,
    ) -> Self {
        self.stages.push(stage);
        self
    }

    /// The engine.
    pub fn engine(&self) -> &E {
        &self.engine
    }

    /// The config.
    pub fn config(&self) -> &TtsDriverConfig {
        &self.config
    }

    /// The request's stages, in order.
    pub fn stages(&self) -> &[Arc<dyn TtsRequestStage>] {
        &self.stages
    }

    /// The text's takes: the text whole, or split
    /// ([`split`](TtsDriverConfig::split)) at the lower of the config's and
    /// the engine's limits, never inside a tag the engine declares.
    pub fn takes(
        &self,
        text: &str,
    ) -> Vec<String> {
        if !self.config.split {
            let text = text.trim();
            return if text.is_empty() {
                Vec::new()
            } else {
                vec![text.into()]
            };
        }
        let limit = self
            .engine
            .max_take_chars()
            .map_or(self.config.max_take_chars, |engine| {
                engine.min(self.config.max_take_chars)
            });
        tts_split_text(text, limit.max(1), &self.engine.capabilities().markup)
    }

    /// `request`, spoken: its voice resolved, its stages run in its
    /// language, its text split into takes ([`takes`](Self::takes)), then
    /// each take the engine's, rendered, through the config's
    /// [`master`](TtsDriverConfig::master) when it has one (its notes added
    /// to the stages', each once), the takes joined by the config's gap.
    /// Take `i`'s seed is the request's plus `i`, so a
    /// seeded request repeats; [`max_seconds`](TtsRequest::max_seconds)
    /// bounds each take.
    ///
    /// # Errors
    /// The engine's, resolving the voice or the language, generating or
    /// rendering; a stage's; the master's; and
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for no text to
    /// speak, or an instruction to an engine that takes none, naming the
    /// opt-in.
    pub fn synthesize(
        &self,
        request: &TtsRequest,
    ) -> BunsenResult<TtsSpeech> {
        let TtsPrepared {
            voice,
            request,
            mut notes,
            texts,
        } = self.prepare(request)?;
        let sample_rate = self.engine.sample_rate();
        let gap = self.gap_samples();
        let mut samples = Vec::new();
        let mut takes = Vec::with_capacity(texts.len());
        for (i, text) in texts.iter().enumerate() {
            let take = self.engine.generate(&TtsTakeRequest {
                text,
                voice: &voice,
                language: request.language.as_deref(),
                instruction: request.instruction.as_deref(),
                seed: request.seed.map(|seed| seed.wrapping_add(i as u64)),
                max_seconds: request.max_seconds,
                sampling: &request.sampling,
            })?;
            takes.push(self.engine.take_info(&take));
            if i > 0 {
                samples.resize(samples.len() + gap, 0.0);
            }
            let rendered = self.engine.render(&take)?;
            match &self.config.master {
                Some(master) => {
                    let mastered = master.try_apply(&rendered, sample_rate)?;
                    samples.extend(mastered.samples);
                    for note in mastered.notes {
                        if !notes.contains(&note) {
                            notes.push(note);
                        }
                    }
                }
                None => samples.extend(rendered),
            }
        }
        Ok(TtsSpeech {
            samples,
            sample_rate,
            takes,
            notes,
        })
    }

    /// The silence between two takes, in samples.
    pub fn gap_samples(&self) -> usize {
        (self.config.take_gap_seconds * f64::from(self.engine.sample_rate())).round() as usize
    }

    /// `request` as [`synthesize`](Self::synthesize) and
    /// [`stream`](Self::stream) take it: its voice resolved, its stages run
    /// in its language, the instruction checked, its text split into takes.
    pub(crate) fn prepare(
        &self,
        request: &TtsRequest,
    ) -> BunsenResult<TtsPrepared<E::Voice>> {
        let voice = self.engine.resolve_voice(&request.voice)?;
        let tag = self
            .engine
            .language_tag(request.language.as_deref(), &voice)?;
        let mut request = request.clone();
        let mut notes = Vec::new();
        for stage in &self.stages {
            stage.check_language(tag.as_ref())?;
            let (next, said) = stage.apply(request, tag.as_ref())?;
            request = next;
            notes.extend(said);
        }
        if request.instruction.is_some() && !self.engine.capabilities().instruction {
            return Err(BunsenError::constraint(
                "this model takes no instruction: drop it, or have the driver strip it \
                 (`strip_instruction`)",
            ));
        }
        let texts = self.takes(&request.text);
        if texts.is_empty() {
            return Err(BunsenError::constraint("no text to speak"));
        }
        Ok(TtsPrepared {
            voice,
            request,
            notes,
            texts,
        })
    }
}

/// A request prepared for its takes ([`TtsDriver::prepare`]).
pub(crate) struct TtsPrepared<V> {
    /// The voice, resolved.
    pub(crate) voice: V,

    /// The request, after its stages.
    pub(crate) request: TtsRequest,

    /// What the stages said.
    pub(crate) notes: Vec<TtsStageNote>,

    /// The takes' texts.
    pub(crate) texts: Vec<String>,
}

impl<E: TtsEngine> TtsSynthesizer for TtsDriver<E> {
    fn capabilities(&self) -> &TtsCapabilities {
        self.engine.capabilities()
    }

    fn sample_rate(&self) -> u32 {
        self.engine.sample_rate()
    }

    fn voices(&self) -> Vec<TtsVoiceInfo> {
        self.engine.voices()
    }

    fn synthesize(
        &self,
        request: &TtsRequest,
    ) -> BunsenResult<TtsSpeech> {
        TtsDriver::synthesize(self, request)
    }

    fn stream<'a>(
        &'a self,
        request: &TtsRequest,
        chunks: TtsChunkPolicy,
    ) -> BunsenResult<Box<dyn TtsSpeechStream + 'a>> {
        driver_speech_stream(self, request, chunks)
    }

    fn build_voice(
        &self,
        reference: &TtsVoiceReference,
        mode: Option<&str>,
    ) -> BunsenResult<TtsVoicePrint> {
        self.engine.build_voice(reference, mode)
    }
}
