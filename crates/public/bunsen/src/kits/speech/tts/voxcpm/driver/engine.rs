//! [`VoxCpmEngine`]: a `VoxCPM` model as a TTS engine.

use alloc::{
    boxed::Box,
    format,
    string::{
        String,
        ToString,
    },
    sync::Arc,
    vec,
    vec::Vec,
};

use burn::{
    Tensor,
    config::Config,
    tensor::Device,
};

use crate::{
    blocks::signals::DacDecoderStreamContext,
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenResult,
        ConstraintError,
        LookupError,
    },
    kits::{
        speech::tts::{
            TtsStop,
            driver::{
                TtsCapabilities,
                TtsChunkPolicy,
                TtsDriver,
                TtsDriverConfig,
                TtsEngine,
                TtsLanguage,
                TtsSamplingOverrides,
                TtsStreamStep,
                TtsTakeInfo,
                TtsTakeRequest,
                TtsTakeStream,
                TtsVoiceChoice,
                TtsVoiceInfo,
                tts_samples,
            },
            voxcpm::{
                CARAMEL_VOICES,
                VoxCpmConstruct,
                VoxCpmTake,
                VoxCpmTakeConfig,
                VoxCpmTakeRow,
                VoxCpmVoice,
                blocks::VoxCpmModelMeta,
            },
        },
        support::{
            text::BunsenLanguageTag,
            tokens::Tokenizer,
        },
    },
    ops::noise::SeededNormalNoise,
};

/// `VoxCPM`'s TTS driver: [`TtsDriver`] over [`VoxCpmEngine`].
pub type VoxCpmDriver<T> = TtsDriver<VoxCpmEngine<T>>;

/// The driver of `engine`. Its text is spoken as typed, as the release
/// speaks it: the release has no normalizer. The engine's declared tags
/// (Caramel-2's pauses) pass the text stage as written, and no take splits
/// one. Its takes are the model's raw render, unmastered: a config with the
/// release's mastering ([`caramel_release_master`](super::caramel_release_master))
/// masters them.
///
/// # Errors
/// As [`TtsDriver::try_new`].
pub fn voxcpm_driver<T: Tokenizer + Send + Sync>(
    engine: VoxCpmEngine<T>
) -> BunsenResult<VoxCpmDriver<T>> {
    TtsDriver::try_new(engine, TtsDriverConfig::new())
}

/// The seed of a take whose request has none: the release's
/// (caramel.py's `generate` and `stream`).
pub const CARAMEL_DEFAULT_SEED: u64 = 697;

/// The release's stream chunks (caramel.py's `stream`): every decode 2
/// patches (0.32 s of Caramel-2's audio, derived: 2 / 6.25), the first
/// included.
///
/// The release's stream is also its own take: 7 flow steps, not
/// `generate`'s 16. That is a take policy
/// ([`VoxCpmTakeConfig::flow`](crate::kits::speech::tts::voxcpm::VoxCpmTakeConfig::flow),
/// through [`VoxCpmEngineConfig::take`]), not a chunk policy: an engine streams
/// the take it generates.
pub const CARAMEL_STREAM_CHUNKS: TtsChunkPolicy = TtsChunkPolicy { first: 2, max: 2 };

/// Config for [`VoxCpmEngine`]; its defaults are Caramel-2's release.
#[derive(Config, Debug)]
pub struct VoxCpmEngineConfig {
    /// The stock voice a request that names none speaks in.
    #[config(default = "String::from(\"caramel-2-female\")")]
    pub default_voice: String,

    /// The languages, each a language tag (`en`) that a request names it
    /// by; the first is a request's when it names none.
    #[config(default = "vec![String::from(\"en\")]")]
    pub languages: Vec<String>,

    /// The seed of a take whose request has none.
    #[config(default = "CARAMEL_DEFAULT_SEED")]
    pub default_seed: u64,

    /// The take's policy (its flow solve, stop rule and cap); `None`, the
    /// construct's ([`VoxCpmConstruct::take`], the release's).
    #[config(default = "None")]
    pub take: Option<VoxCpmTakeConfig>,
}

impl VoxCpmEngineConfig {
    /// What the engine says of the stock voices `names`: each a stock voice
    /// of the default language (the first of
    /// [`languages`](Self::languages)); Caramel-2's with the gender its name
    /// says ([`CARAMEL_VOICES`]).
    ///
    /// A listing that reads a release's voice names without loading its model
    /// says the same of them as the engine.
    pub fn voice_list<'a>(
        &self,
        names: impl IntoIterator<Item = &'a str>,
    ) -> Vec<TtsVoiceInfo> {
        names
            .into_iter()
            .map(|name| TtsVoiceInfo {
                default_language: self.languages.first().cloned(),
                gender: CARAMEL_VOICES
                    .iter()
                    .find(|(voice, _)| *voice == name)
                    .map(|(_, gender)| gender.to_string()),
                ..TtsVoiceInfo::stock(name.to_string())
            })
            .collect()
    }
}

/// A voice, as [`VoxCpmEngine`] speaks in it.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VoxCpmSpeaker {
    /// A stock voice, by its name in the construct's
    /// [`voices`](VoxCpmConstruct::voices).
    Stock(String),
}

/// A `VoxCPM` model as a TTS engine ([`TtsEngine`]): a take's patches
/// generated one at a time ([`VoxCpmTake`]) over a stock voice's prefixes,
/// rendered whole by the vocoder, or streamed.
///
/// - A voice is a stock voice of the construct's
///   [`voices`](VoxCpmConstruct::voices) (Caramel-2's `caramel-2-female`, the
///   default, and `caramel-2-male`); it clones none.
/// - A language is one of the config's
///   [`languages`](VoxCpmEngineConfig::languages) (`en` for Caramel-2).
/// - An instruction is free text, a tone, put before the text in parentheses
///   ([`VoxCpmPromptConfig::ids`]); the release's named tones are
///   [`CARAMEL_TONES`](crate::kits::speech::tts::voxcpm::CARAMEL_TONES).
/// - Inline tags: the prompt's declared tags ([`VoxCpmPromptConfig::markup`],
///   Caramel-2's pauses `<p:200>`, `<p:500>`, `<p:900>`) are its
///   [`markup`](TtsCapabilities::markup), each read as its own id.
/// - The take is the release's ([`VoxCpmTakeConfig`]: 16 flow steps, the
///   `cosine125_180` guidance weights), one row: the raw first attempt, as
///   `best_of = 1`. Its noise is drawn on the host from the request's seed, or
///   [`default_seed`](VoxCpmEngineConfig::default_seed) (697, the release's)
///   without one, by [`SeededNormalNoise`]: the same take for a seed on every
///   backend, but not the release's take for that seed, as MLX's random numbers
///   are not drawn here. bunsen's take for a seed is its own.
/// - A take ends on the stop head ([`TtsStop::End`]), or at its cap
///   ([`TtsStop::Budget`]): the text's allowance, the release's 4096 patches,
///   or the request's [`max_seconds`](TtsTakeRequest::max_seconds) at the patch
///   rate (6.25 a second for Caramel-2, derived: 48000 / (1920 · 4)). Its
///   frames are patches, one a generation step.
/// - Sampling overrides are refused: a flow model samples no codes, so none
///   applies, and none is ignored.
/// - A stream ([`start_stream`](TtsEngine::start_stream)) is the same take, a
///   patch a step: each patch is final once solved (a stop ends the take after
///   its patch, taking none back), and the final patches go through the
///   vocoder's stream
///   ([`DacDecoder::forward_stream`](crate::blocks::signals::DacDecoder::forward_stream))
///   as the chunk policy groups them. Every vocoder layer is causal, so any
///   grouping gives the render's samples, to rounding;
///   [`CARAMEL_STREAM_CHUNKS`] is the release's grouping.
///
/// [`VoxCpmPromptConfig::ids`]: crate::kits::speech::tts::voxcpm::VoxCpmPromptConfig::ids
/// [`VoxCpmPromptConfig::markup`]: crate::kits::speech::tts::voxcpm::VoxCpmPromptConfig::markup
#[derive(Debug)]
pub struct VoxCpmEngine<T: Tokenizer> {
    construct: Arc<VoxCpmConstruct>,
    tokenizer: T,
    capabilities: TtsCapabilities,
    config: VoxCpmEngineConfig,
}

impl<T: Tokenizer> VoxCpmEngine<T> {
    /// The engine of a loaded model, its text read by `tokenizer` (the
    /// construct's [`tokenizer`](VoxCpmConstruct::tokenizer) file).
    ///
    /// # Errors
    /// [`Absent`](crate::errors::BunsenErrorCategory::Absent) for a default
    /// voice the model does not have;
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for no
    /// languages, or one that is not a language tag.
    pub fn try_new(
        construct: Arc<VoxCpmConstruct>,
        tokenizer: T,
        config: VoxCpmEngineConfig,
    ) -> BunsenResult<Self> {
        if config.languages.is_empty() {
            return Err(ConstraintError::zero_or_empty("VoxCpmEngineConfig", "languages").into());
        }
        let languages = config
            .languages
            .iter()
            .map(|key| {
                Ok(TtsLanguage {
                    key: key.clone(),
                    tag: BunsenLanguageTag::parse(key)?,
                })
            })
            .collect::<BunsenResult<Vec<_>>>()?;
        stock_voice(&construct, &config.default_voice)?;
        let capabilities = TtsCapabilities {
            languages,
            default_voice: Some(config.default_voice.clone()),
            stock_voices: true,
            described_voices: false,
            instruction: true,
            clone_modes: Vec::new(),
            markup: construct.prompt.markup(),
        };
        Ok(Self {
            construct,
            tokenizer,
            capabilities,
            config,
        })
    }

    /// The model.
    pub fn construct(&self) -> &VoxCpmConstruct {
        &self.construct
    }

    /// The config.
    pub fn config(&self) -> &VoxCpmEngineConfig {
        &self.config
    }

    /// The take's policy: the config's, or the construct's.
    pub fn take_config(&self) -> &VoxCpmTakeConfig {
        self.config.take.as_ref().unwrap_or(&self.construct.take)
    }

    /// The patches a second of output holds: the sample rate over a patch's
    /// samples (the vocoder's hop times the patch size).
    pub fn patch_rate(&self) -> f64 {
        let samples = self.construct.vocoder_config.hop() * self.construct.model.patch_size();
        f64::from(self.construct.sample_rate) / samples as f64
    }

    fn device(&self) -> Device {
        self.construct.model.local_dit.in_proj.weight.device()
    }

    /// A take's patches as the vocoder reads them: `[N, P, F]` to `[1, F, N
    /// · P]`, in the vocoder's dtype.
    fn latents(
        &self,
        patches: Tensor<3>,
    ) -> Tensor<3> {
        let [n, p, f] = patches.dims();
        let dtype = self.construct.vocoder.output.conv.weight.val().dtype();
        patches
            .reshape([n * p, f])
            .swap_dims(0, 1)
            .unsqueeze_dim::<3>(0)
            .cast(dtype)
    }

    /// A take, started: its prompt (the text, its instruction before it),
    /// its cap (the take's policy, bounded by the request's length), its
    /// noise from its seed, prefilled over its voice. What
    /// [`generate`](TtsEngine::generate) and
    /// [`start_stream`](TtsEngine::start_stream) share.
    ///
    /// # Errors
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
    /// request that sets a sampling override; as
    /// [`VoxCpmPromptConfig::ids`](crate::kits::speech::tts::voxcpm::VoxCpmPromptConfig::ids)
    /// and [`VoxCpmTake::try_start`].
    fn start_take(
        &self,
        take: &TtsTakeRequest<'_, VoxCpmSpeaker>,
    ) -> BunsenResult<VoxCpmTake> {
        if *take.sampling != TtsSamplingOverrides::default() {
            return Err(BunsenError::unsupported(format!(
                "VoxCPM solves each patch from noise by a flow, sampling no codes: a sampling \
                 override ({:?}) does not apply to it",
                take.sampling
            )));
        }
        let VoxCpmSpeaker::Stock(name) = take.voice;
        let voice = stock_voice(&self.construct, name)?;
        let construct = &self.construct;
        let model = &construct.model;
        let ids = construct
            .prompt
            .ids(&self.tokenizer, take.text, take.instruction)?;
        let mut config = self.take_config().clone();
        if let Some(patches) = take.max_frames(self.patch_rate()) {
            config.max_patches = config.max_patches.min(patches);
        }
        let shape = config.try_shape(ids.len(), voice.len(), model.max_length())?;
        let noise = SeededNormalNoise::tensor(
            take.seed.unwrap_or(self.config.default_seed),
            [shape.cap, 1, model.patch_size(), model.feat_dim()],
            &self.device(),
        );
        VoxCpmTake::try_start(model, &config, &ids, voice, noise)
    }
}

/// What a take of `frames` patches was: a patch a step, ended by its stop
/// when `stopped`, else by its cap.
fn voxcpm_take_info(
    frames: usize,
    stopped: bool,
) -> TtsTakeInfo {
    TtsTakeInfo {
        frames,
        steps: frames,
        stop: if stopped {
            TtsStop::End
        } else {
            TtsStop::Budget
        },
    }
}

/// The voice `name` of `construct`.
///
/// # Errors
/// [`Absent`](crate::errors::BunsenErrorCategory::Absent), naming the
/// voices, for one it does not have.
fn stock_voice<'a>(
    construct: &'a VoxCpmConstruct,
    name: &str,
) -> BunsenResult<&'a VoxCpmVoice> {
    construct.voices.get(name).ok_or_else(|| {
        BunsenError::absent(
            LookupError::missing("voice", name).with_candidates(construct.voices.keys().cloned()),
        )
    })
}

impl<T: Tokenizer + Send + Sync> TtsEngine for VoxCpmEngine<T> {
    type Take = VoxCpmTakeRow;
    type Voice = VoxCpmSpeaker;

    fn capabilities(&self) -> &TtsCapabilities {
        &self.capabilities
    }

    fn sample_rate(&self) -> u32 {
        self.construct.sample_rate
    }

    /// The construct's voices, as [`VoxCpmEngineConfig::voice_list`] says
    /// them.
    fn voices(&self) -> Vec<TtsVoiceInfo> {
        self.config
            .voice_list(self.construct.voices.keys().map(String::as_str))
    }

    fn resolve_voice(
        &self,
        choice: &TtsVoiceChoice,
    ) -> BunsenResult<VoxCpmSpeaker> {
        let stock = |name: &str| {
            stock_voice(&self.construct, name)?;
            Ok(VoxCpmSpeaker::Stock(name.to_string()))
        };
        match choice {
            TtsVoiceChoice::Default => stock(&self.config.default_voice),
            TtsVoiceChoice::Stock(name) => stock(name),
            other => Err(BunsenError::unsupported(format!(
                "VoxCPM speaks in its stock voices; not {other:?}"
            ))
            .with_blame(BunsenBlame::Resource)),
        }
    }

    fn language_tag(
        &self,
        language: Option<&str>,
        _voice: &VoxCpmSpeaker,
    ) -> BunsenResult<Option<BunsenLanguageTag>> {
        let languages = &self.capabilities.languages;
        let Some(key) = language else {
            return Ok(Some(languages[0].tag.clone()));
        };
        languages
            .iter()
            .find(|l| l.key == key)
            .map(|l| Some(l.tag.clone()))
            .ok_or_else(|| {
                BunsenError::absent(
                    LookupError::missing("language", key)
                        .with_candidates(languages.iter().map(|l| l.key.clone())),
                )
            })
    }

    /// The take: its prompt (the text, its instruction before it), its cap
    /// (the take's policy, bounded by the request's length), its noise from
    /// its seed, run to its end.
    ///
    /// # Errors
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
    /// request that sets a sampling override; as
    /// [`VoxCpmPromptConfig::ids`](crate::kits::speech::tts::voxcpm::VoxCpmPromptConfig::ids)
    /// and [`VoxCpmTake::try_start`].
    fn generate(
        &self,
        take: &TtsTakeRequest<'_, VoxCpmSpeaker>,
    ) -> BunsenResult<VoxCpmTakeRow> {
        Ok(self
            .start_take(take)?
            .run(&self.construct.model)
            .into_iter()
            .next()
            .expect("a take of one row"))
    }

    /// [`generate`](TtsEngine::generate)'s take as a stream: a patch a step,
    /// the final patches decoded through the vocoder's stream as `chunks`
    /// groups them.
    ///
    /// # Errors
    /// As `generate`.
    fn start_stream<'a>(
        &'a self,
        take: &TtsTakeRequest<'_, VoxCpmSpeaker>,
        chunks: TtsChunkPolicy,
    ) -> BunsenResult<Box<dyn TtsTakeStream + 'a>> {
        Ok(Box::new(VoxCpmTakeStream {
            engine: self,
            run: self.start_take(take)?,
            vocoder: self.construct.vocoder.new_stream_context(),
            decoded: 0,
            chunks,
        }))
    }

    fn render(
        &self,
        take: &VoxCpmTakeRow,
    ) -> BunsenResult<Vec<f32>> {
        tts_samples(
            self.construct
                .vocoder
                .forward(self.latents(take.patches.clone())),
        )
    }

    fn take_info(
        &self,
        take: &VoxCpmTakeRow,
    ) -> TtsTakeInfo {
        voxcpm_take_info(take.patches.dims()[0], take.stopped)
    }
}

/// A `VoxCPM` take as a stream ([`TtsEngine::start_stream`]): a patch a
/// step, each final once solved; the final patches not yet decoded go
/// through the vocoder's stream as the chunk policy groups them.
struct VoxCpmTakeStream<'a, T: Tokenizer> {
    engine: &'a VoxCpmEngine<T>,
    /// The take, of one row.
    run: VoxCpmTake,
    vocoder: DacDecoderStreamContext,
    /// The patches decoded.
    decoded: usize,
    chunks: TtsChunkPolicy,
}

impl<T: Tokenizer + Send + Sync> TtsTakeStream for VoxCpmTakeStream<'_, T> {
    fn step(&mut self) -> BunsenResult<TtsStreamStep> {
        let construct = &self.engine.construct;
        self.run.step(&construct.model);
        let frames = self.run.index();
        let done = self.run.is_done();
        let mut samples = Vec::new();
        if self
            .chunks
            .decode_now(frames - self.decoded, self.decoded, done)
        {
            let patches = Tensor::cat(self.run.patches[self.decoded..].to_vec(), 0);
            samples = tts_samples(
                construct
                    .vocoder
                    .forward_stream(self.engine.latents(patches), &mut self.vocoder),
            )?;
            self.decoded = frames;
        }
        Ok(TtsStreamStep {
            samples,
            end: done.then(|| voxcpm_take_info(frames, self.run.lengths[0].is_some())),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each name a stock voice of the first language, with Caramel-2's
    /// gender where its name has one; no language without languages.
    #[test]
    fn test_voice_list() {
        let config = VoxCpmEngineConfig::new();
        let voices = config.voice_list(["caramel-2-male", "other"]);
        let said: Vec<(&str, Option<&str>, Option<&str>)> = voices
            .iter()
            .map(|v| {
                (
                    v.name.as_str(),
                    v.gender.as_deref(),
                    v.default_language.as_deref(),
                )
            })
            .collect();
        assert_eq!(
            said,
            [
                ("caramel-2-male", Some("male"), Some("en")),
                ("other", None, Some("en")),
            ]
        );
        let bare = config.with_languages(Vec::new());
        assert_eq!(bare.voice_list(["x"])[0].default_language, None);
    }
}
