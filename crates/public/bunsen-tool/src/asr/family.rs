//! The model families and kits, and loading a model with its info card.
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
        resources::{
            LoadedResourceSet,
            ResourceCache,
            ResourceCacheOptions,
        },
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

use crate::{
    asr::{
        parakeet::ParakeetFlags,
        qwen3_asr::Qwen3AsrFlags,
        voxtral::VoxtralFlags,
        whisper,
    },
    support::{
        ModelFit,
        fetch_fitting,
    },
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

/// What `list` and `fetch` serve: a speech recognizer's family, or the
/// diarizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsrKit {
    /// A speech recognizer's family.
    Asr(AsrFamily),

    /// The speaker diarizer: Sortformer.
    Diarizer,
}

impl From<AsrFamily> for AsrKit {
    fn from(family: AsrFamily) -> Self {
        AsrKit::Asr(family)
    }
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

    /// The families whose kits list `name` ([`AsrKit::lists`]).
    ///
    /// # Errors
    /// As [`AsrKit::lists`].
    pub fn listing(name: &str) -> BunsenResult<Vec<AsrFamily>> {
        let mut families = Vec::new();
        for family in AsrFamily::ALL {
            if AsrKit::Asr(family).lists(name)? {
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
    /// with `flags`' `--vocab` over it. Also returns the build that answered
    /// `spec`, for the command to report
    /// ([`log_build`](crate::support::log_build)).
    pub fn load<F: FamilyFlags>(
        self,
        spec: &str,
        flags: &F,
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
                    whisper::resolve(spec, flags.whisper(), cache)?,
                    cache,
                    device,
                    policy,
                )?,
                AsrConstructWrapper::Whisper,
            ),
        })
    }
}

impl AsrKit {
    /// The kit's command name.
    pub fn name(self) -> &'static str {
        match self {
            AsrKit::Asr(family) => family.name(),
            AsrKit::Diarizer => "diarize",
        }
    }

    /// The model `--model` names when it is not given.
    pub fn default_model(self) -> &'static str {
        match self {
            AsrKit::Asr(family) => family.default_model(),
            AsrKit::Diarizer => DEFAULT_SORTFORMER_MODEL,
        }
    }

    /// Whether the kit's factory lists `name`, a row's name or alias, with
    /// or without its provider (`catalog:openai/small`), case aside: a
    /// row named in the build catalog's form answers its shorter spellings too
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

    /// Its kit's entry in bunsen's tables ([`asr_kit_factories`],
    /// [`diarizer_kit_factories`]): its providers, rows and fetch.
    ///
    /// # Errors
    /// When a kit's factory doesn't build.
    pub fn kit(self) -> BunsenResult<Box<dyn KitFactory>> {
        let (kits, name) = match self {
            AsrKit::Asr(AsrFamily::Whisper) => (asr_kit_factories()?, WHISPER_KIT),
            AsrKit::Asr(AsrFamily::Parakeet) => (asr_kit_factories()?, PARAKEET_KIT),
            AsrKit::Asr(AsrFamily::Qwen3Asr) => (asr_kit_factories()?, QWEN3_ASR_KIT),
            AsrKit::Asr(AsrFamily::Voxtral) => (asr_kit_factories()?, VOXTRAL_KIT),
            AsrKit::Diarizer => (diarizer_kit_factories()?, SORTFORMER_KIT),
        };
        kits.into_iter()
            .find(|kit| kit.kit() == name)
            .ok_or_else(|| BunsenError::internal(format!("no speech kit {name}")))
    }

    /// Brings every resource of `name` into `cache`, fetching what is not
    /// local, held to `fit` ([`fetch_fitting`]): the build's id, and what the
    /// cache holds for it. A path's plan takes the vocabulary its
    /// checkpoint's layout selects, and a name's checkpoint must scan as its
    /// prefab.
    ///
    /// # Errors
    /// As [`fetch_fitting`].
    pub fn fetch(
        self,
        name: &str,
        fit: Option<ModelFit>,
        cache: &ResourceCache,
    ) -> BunsenResult<(String, LoadedResourceSet)> {
        fetch_fitting(self.kit()?.as_ref(), name, fit, cache)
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

/// A family's own transcription flags: paths, not policy.
pub trait FamilyFlags: std::fmt::Debug {
    /// Whisper's, when these are Whisper's.
    fn whisper(&self) -> Option<&whisper::WhisperFlags> {
        None
    }

    /// The cache options these flags call for, over `options`.
    fn cache_options(
        &self,
        options: ResourceCacheOptions,
    ) -> ResourceCacheOptions {
        match self.whisper() {
            Some(whisper) => whisper.cache_options(options),
            None => options,
        }
    }
}

impl FamilyFlags for whisper::WhisperFlags {
    fn whisper(&self) -> Option<&whisper::WhisperFlags> {
        Some(self)
    }
}

impl FamilyFlags for ParakeetFlags {}

impl FamilyFlags for Qwen3AsrFlags {}

impl FamilyFlags for VoxtralFlags {}

/// `$body` with `$flags` the family `$family`'s own flags: `$whisper`
/// (a [`WhisperFlags`](crate::asr::whisper::WhisperFlags)) for Whisper, the
/// others' defaults, as no other family has any. A macro, as each family's
/// flags are their own type.
macro_rules! with_flags {
    ($family:expr, $whisper:expr, $flags:ident => $body:expr) => {
        match $family {
            $crate::asr::AsrFamily::Parakeet => {
                let $flags = $crate::asr::parakeet::ParakeetFlags::default();
                $body
            }
            $crate::asr::AsrFamily::Qwen3Asr => {
                let $flags = $crate::asr::qwen3_asr::Qwen3AsrFlags::default();
                $body
            }
            $crate::asr::AsrFamily::Voxtral => {
                let $flags = $crate::asr::voxtral::VoxtralFlags::default();
                $body
            }
            $crate::asr::AsrFamily::Whisper => {
                let $flags = $whisper.clone();
                $body
            }
        }
    };
}
pub(crate) use with_flags;

#[cfg(test)]
mod tests {
    use bunsen_app::cache::WeightsCacheArgs;

    use super::*;

    /// Offline, over an empty cache, a name the family does not have is a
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
        for kit in [
            AsrKit::Asr(AsrFamily::Parakeet),
            AsrKit::Asr(AsrFamily::Qwen3Asr),
            AsrKit::Asr(AsrFamily::Voxtral),
            AsrKit::Asr(AsrFamily::Whisper),
            AsrKit::Diarizer,
        ] {
            let unknown = kit.fetch("no/such-model", None, &cache);
            assert!(unknown.is_err(), "{}", kit.name());
            let known = kit.fetch(kit.default_model(), None, &cache);
            assert!(known.is_err(), "{} fetched offline", kit.name());
        }
        assert!(cache.cached_files(&Default::default()).unwrap().is_empty());
    }
}
