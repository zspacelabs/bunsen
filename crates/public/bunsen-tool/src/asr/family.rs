//! The model families, their tasks' choice, and loading a model.
use std::{
    sync::Arc,
    time::Instant,
};

use bunsen::{
    data::{
        builds::{
            BuildSummary,
            ConstructInit,
            DeferredBuild,
            KitFactory,
            Loaded,
        },
        catalog::lookup::LeafMatch,
        formats::LoadPolicy,
        resources::ResourceCache,
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::speech::{
        asr::{
            parakeet::{
                ParakeetConstruct,
                pretrained::{
                    DEFAULT_PARAKEET_MODEL,
                    PARAKEET_KIT,
                    default_parakeet_factory,
                },
            },
            pretrained::asr_kit_factories,
            qwen3_asr::{
                Qwen3AsrConstruct,
                pretrained::{
                    DEFAULT_QWEN3_ASR_MODEL,
                    QWEN3_ASR_KIT,
                    default_qwen3_asr_factory,
                },
            },
            voxtral::{
                VoxtralConstruct,
                pretrained::{
                    DEFAULT_VOXTRAL_MODEL,
                    VOXTRAL_KIT,
                    default_voxtral_factory,
                },
            },
            whisper::{
                WhisperConstruct,
                pretrained::WHISPER_KIT,
            },
        },
        diarization::{
            pretrained::diarizer_kit_factories,
            sortformer::pretrained::{
                DEFAULT_SORTFORMER_MODEL,
                SORTFORMER_KIT,
            },
        },
    },
};
use burn::tensor::Device;
use clap::{
    ValueEnum,
    builder::PossibleValue,
};

use crate::{
    asr::whisper::{
        self,
        WhisperFlags,
    },
    support::ModelTask,
};

/// A model family: one kit, its factory, and its default model.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AsrFamily {
    /// NVIDIA's Parakeet TDT.
    Parakeet,

    /// Qwen's Qwen3-ASR.
    Qwen3Asr,

    /// Mistral's Voxtral Realtime.
    Voxtral,

    /// `OpenAI`'s Whisper.
    Whisper,
}

/// A loaded model of one family.
#[derive(Clone, Debug)]
pub enum AsrConstructWrapper {
    /// A Parakeet TDT construct.
    Parakeet(Arc<ParakeetConstruct>),

    /// A Qwen3-ASR construct.
    Qwen3Asr(Arc<Qwen3AsrConstruct>),

    /// A Voxtral Realtime construct.
    Voxtral(Arc<VoxtralConstruct>),

    /// A Whisper construct, which `transcribe` drives through a stream driver.
    Whisper(Arc<WhisperConstruct>),
}

impl<'de> serde::Deserialize<'de> for AsrFamily {
    /// By [`name`](AsrFamily::name): `parakeet`, `qwen3-asr`, `voxtral`,
    /// `whisper`.
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        AsrFamily::from_name(&name).ok_or_else(|| {
            let names: Vec<&str> = AsrFamily::ALL.iter().map(|f| f.name()).collect();
            serde::de::Error::custom(format!("`{name}` is not a family: {}", names.join(", ")))
        })
    }
}

impl AsrFamily {
    /// Every family.
    pub const ALL: [AsrFamily; 4] = [
        AsrFamily::Parakeet,
        AsrFamily::Qwen3Asr,
        AsrFamily::Voxtral,
        AsrFamily::Whisper,
    ];

    /// The families whose kits list `name` ([`lists`](Self::lists)).
    ///
    /// # Errors
    /// As [`lists`](Self::lists).
    pub fn listing(name: &str) -> BunsenResult<Vec<AsrFamily>> {
        let mut families = Vec::new();
        for family in AsrFamily::ALL {
            if family.lists(name)? {
                families.push(family);
            }
        }
        Ok(families)
    }

    /// The family whose command name is `name`.
    pub fn from_name(name: &str) -> Option<AsrFamily> {
        AsrFamily::ALL.into_iter().find(|f| f.name() == name)
    }

    /// The family's command name.
    pub fn name(self) -> &'static str {
        match self {
            AsrFamily::Parakeet => "parakeet",
            AsrFamily::Qwen3Asr => "qwen3-asr",
            AsrFamily::Voxtral => "voxtral",
            AsrFamily::Whisper => "whisper",
        }
    }

    /// The model `--model` names when it is not given.
    pub fn default_model(self) -> &'static str {
        match self {
            AsrFamily::Parakeet => DEFAULT_PARAKEET_MODEL,
            AsrFamily::Qwen3Asr => DEFAULT_QWEN3_ASR_MODEL,
            AsrFamily::Voxtral => DEFAULT_VOXTRAL_MODEL,
            AsrFamily::Whisper => "openai/base",
        }
    }

    /// Loads `spec` through `cache`, and logs its info card at `INFO`:
    /// a row of the family's factory, or for Whisper a checkpoint's path,
    /// with `whisper`'s `--vocab` over it (the other families read no flags).
    /// Also returns the build that answered `spec`, for the command to report
    /// ([`log_build`](crate::support::log_build)).
    pub fn load(
        self,
        spec: &str,
        whisper: &WhisperFlags,
        cache: &ResourceCache,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<(AsrConstructWrapper, BuildSummary)> {
        fn split<T>(
            loaded: Loaded<T>,
            wrap: impl FnOnce(Arc<T>) -> AsrConstructWrapper,
        ) -> (AsrConstructWrapper, BuildSummary) {
            (wrap(loaded.handle), loaded.summary)
        }
        Ok(match self {
            AsrFamily::Parakeet => split(
                load_logged(
                    default_parakeet_factory()?.resolve(spec, cache)?,
                    cache,
                    device,
                    policy,
                )?,
                AsrConstructWrapper::Parakeet,
            ),
            AsrFamily::Qwen3Asr => split(
                load_logged(
                    default_qwen3_asr_factory()?.resolve(spec, cache)?,
                    cache,
                    device,
                    policy,
                )?,
                AsrConstructWrapper::Qwen3Asr,
            ),
            AsrFamily::Voxtral => split(
                load_logged(
                    default_voxtral_factory()?.resolve(spec, cache)?,
                    cache,
                    device,
                    policy,
                )?,
                AsrConstructWrapper::Voxtral,
            ),
            AsrFamily::Whisper => split(
                load_logged(
                    whisper::resolve(spec, Some(whisper), cache)?,
                    cache,
                    device,
                    policy,
                )?,
                AsrConstructWrapper::Whisper,
            ),
        })
    }
}

impl AsrFamily {
    /// Whether the family's kit lists `name`, a row's name or alias, with or
    /// without its provider (`catalog:openai/small`), case aside: a row named
    /// in the build catalog's form answers its shorter spellings too
    /// (`openai/small` for `openai/whisper/small`), as its provider's lookup
    /// takes them.
    ///
    /// # Errors
    /// As [`kit`](Self::kit) and its rows.
    pub fn lists(
        self,
        name: &str,
    ) -> BunsenResult<bool> {
        let rows = self.kit()?.rows()?;
        Ok(rows.iter().any(|(id, row)| {
            let provider = id.split_once(':').map_or(id.as_str(), |(p, _)| p);
            let bare = match name.split_once(':') {
                Some((p, bare)) if p.eq_ignore_ascii_case(provider) => bare,
                Some(_) => return false,
                None => name,
            };
            row.name.matches_query(bare, LeafMatch::Exact) || row.answers_to(bare)
        }))
    }

    /// The family's kit in bunsen's table ([`asr_kit_factories`]): its
    /// providers, rows and fetch.
    ///
    /// # Errors
    /// When a kit's factory doesn't build.
    pub fn kit(self) -> BunsenResult<Box<dyn KitFactory>> {
        let name = match self {
            AsrFamily::Whisper => WHISPER_KIT,
            AsrFamily::Parakeet => PARAKEET_KIT,
            AsrFamily::Qwen3Asr => QWEN3_ASR_KIT,
            AsrFamily::Voxtral => VOXTRAL_KIT,
        };
        kit_of(asr_kit_factories()?, name)
    }
}

/// The kit named `name` among `kits`.
///
/// # Errors
/// [`Internal`](bunsen::errors::BunsenErrorKind::Internal) when none is.
fn kit_of(
    kits: Vec<Box<dyn KitFactory>>,
    name: &str,
) -> BunsenResult<Box<dyn KitFactory>> {
    kits.into_iter()
        .find(|kit| kit.kit() == name)
        .ok_or_else(|| BunsenError::internal(format!("no speech kit {name}")))
}

/// `speech transcribe`'s models: every speech recognizer family's. Its runs
/// choose through the presets ([`AsrConstructArgs`](crate::asr::AsrConstructArgs));
/// its `list` and `fetch` through this.
#[derive(Debug)]
pub struct SpeechTranscribeTask;

impl ModelTask for SpeechTranscribeTask {
    type Family = AsrFamily;

    const COMMAND: &'static str = "speech transcribe";
    /// None, so `--model` alone chooses.
    const DEFAULTS: &'static str = "[]";

    fn families() -> BunsenResult<Vec<AsrFamily>> {
        Ok(AsrFamily::ALL.to_vec())
    }

    fn family_name(family: AsrFamily) -> &'static str {
        family.name()
    }

    fn family_value(family: AsrFamily) -> PossibleValue {
        family.to_possible_value().expect("every family is a value")
    }

    fn kits(family: AsrFamily) -> BunsenResult<Vec<Box<dyn KitFactory>>> {
        Ok(vec![family.kit()?])
    }

    /// The family's default model, or across families Parakeet's, the
    /// default preset's model.
    fn default_model(family: Option<AsrFamily>) -> BunsenResult<String> {
        Ok(family
            .unwrap_or(AsrFamily::Parakeet)
            .default_model()
            .to_string())
    }
}

/// `speech diarize`'s models: the diarizer's, Sortformer's.
#[derive(Debug)]
pub struct SpeechDiarizeTask;

impl ModelTask for SpeechDiarizeTask {
    type Family = ();

    const COMMAND: &'static str = "speech diarize";
    /// None, so `--model` alone chooses.
    const DEFAULTS: &'static str = "[]";

    fn families() -> BunsenResult<Vec<()>> {
        Ok(vec![()])
    }

    fn family_name((): ()) -> &'static str {
        SORTFORMER_KIT
    }

    fn kits((): ()) -> BunsenResult<Vec<Box<dyn KitFactory>>> {
        Ok(vec![kit_of(diarizer_kit_factories()?, SORTFORMER_KIT)?])
    }

    fn default_model(_: Option<()>) -> BunsenResult<String> {
        Ok(DEFAULT_SORTFORMER_MODEL.to_string())
    }
}

/// Loads `deferred` under `policy`, logging what it is and where its files
/// came from: the model's info card. The [`Loaded`] keeps the build's
/// [`summary`](Loaded::summary), for the command to report.
pub fn load_logged<H: ConstructInit>(
    deferred: DeferredBuild<H>,
    cache: &ResourceCache,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<Loaded<H::Construct>> {
    let t0 = Instant::now();
    let loaded = deferred.load(cache, device, policy)?;
    log::info!("model: {}", loaded.summary);
    if let Some((_, row)) = deferred.model.build() {
        log::info!("  {}", row.description);
        if let Some(license) = &row.license {
            log::info!("  license: {license}");
        }
        if let Some(origin) = &row.origin {
            log::info!("  origin: {origin}");
        }
    }
    for (key, part) in &loaded.resources.parts {
        log::info!("  {key}: {} ({})", part.path.display(), part.provenance);
    }
    log::info!("  device: {device:?}; loaded in {:.1?}", t0.elapsed());
    Ok(loaded)
}

#[cfg(test)]
mod tests {
    use bunsen_app::cache::WeightsCacheArgs;

    use super::*;

    /// Offline, over an empty cache, a name a family does not have is a
    /// lookup error, and one it has cannot be fetched; nothing is written.
    #[test]
    fn test_fetch_offline() {
        let dir = tempfile::tempdir().unwrap();
        let cache = WeightsCacheArgs {
            cache_dir: Some(dir.path().to_path_buf()),
            offline: true,
            converted_weights: bunsen_app::cache::ConvertedWeightsArg::Off,
        }
        .init()
        .unwrap();
        for family in AsrFamily::ALL {
            let unknown = SpeechTranscribeTask::fetch(Some(family), "no/such-model", None, &cache);
            assert!(unknown.is_err(), "{}", family.name());
            let known =
                SpeechTranscribeTask::fetch(Some(family), family.default_model(), None, &cache);
            assert!(known.is_err(), "{} fetched offline", family.name());
        }
        assert!(SpeechDiarizeTask::fetch(None, "no/such-model", None, &cache).is_err());
        assert!(
            SpeechDiarizeTask::fetch(None, DEFAULT_SORTFORMER_MODEL, None, &cache).is_err(),
            "the diarizer fetched offline"
        );
        assert!(cache.cached_files(&Default::default()).unwrap().is_empty());
    }
}
