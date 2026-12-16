//! # Constructing a Whisper pretrained

use alloc::{
    fmt,
    sync::Arc,
};
use core::error::Error;

use burn::tensor::Device;

use crate::{
    data::{
        builds::{
            BuildRef,
            ConstructInit,
            GEOMETRY,
        },
        catalog::presets::ResolvedPresetSet,
        formats::SafetensorsCheckpoint,
        resources::{
            Fuse,
            GIVEN_NAMESPACE,
            LoadedResourceSet,
            PYTORCH,
            ResourceCache,
            ResourceSet,
            SAFETENSORS,
        },
    },
    errors::{
        BunsenBlame,
        BunsenCause,
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ResultContext,
    },
    kits::{
        speech::asr::whisper::{
            Whisper,
            WhisperApiConfig,
            WhisperConstruct,
            WhisperGeometry,
            WhisperPolicy,
            interop::{
                WhisperScanDefaults,
                openai_whisper,
                transformers,
            },
            pretrained::{
                CHECKPOINT,
                VOCABULARY,
                WHISPER_KIT,
                WhisperVocabulary,
            },
        },
        support::{
            model_config::resolve_ref_presets,
            tokens::TiktokenRanks,
        },
    },
};

/// A checkpoint scanned to a geometry other than the one its model
/// promises: the files at a name are not the model the name claims.
///
/// As a [`BunsenCause`], it is the cause of the
/// [`Malformed`](BunsenErrorCategory::Malformed) error, blamed on the
/// [`Resource`](BunsenBlame::Resource), that
/// [`WhisperConstructConfig::scan`] (and so
/// [`plan`](ConstructInit::plan)) returns for it. A caller that wants to tell
/// this apart from a checkpoint it could not read at all finds it with
/// [`BunsenError::find`]:
///
/// ```
/// use bunsen::{
///     errors::{
///         BunsenBlame,
///         BunsenError,
///         BunsenErrorCategory,
///     },
///     kits::speech::asr::whisper::{
///         WhisperGeometry,
///         pretrained::GeometryMismatch,
///     },
/// };
///
/// let e = BunsenError::from(GeometryMismatch::new(
///     "catalog:openai/tiny",
///     WhisperGeometry::openai(80, 51865, 384, 4, 4),
///     WhisperGeometry::openai(80, 51865, 512, 6, 6),
/// ));
/// assert_eq!(e.category(), BunsenErrorCategory::Malformed);
/// assert_eq!(e.blame(), BunsenBlame::Resource);
/// assert_eq!(e.details(), None);
/// let mismatch = e.find::<GeometryMismatch>().unwrap();
/// assert_eq!(mismatch.model, "catalog:openai/tiny");
/// ```
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeometryMismatch {
    /// The model's id, as [`BuildRef::id`] gives it.
    pub model: String,
    /// The geometry the model promises.
    pub expected: WhisperGeometry,
    /// The geometry the checkpoint scanned to.
    pub found: WhisperGeometry,
}

impl GeometryMismatch {
    /// `model`'s checkpoint scanned to `found`, not the promised `expected`.
    pub fn new(
        model: impl Into<String>,
        expected: WhisperGeometry,
        found: WhisperGeometry,
    ) -> Self {
        Self {
            model: model.into(),
            expected,
            found,
        }
    }
}

impl fmt::Display for GeometryMismatch {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(
            f,
            "{}: the checkpoint's geometry is {:?}, not the promised {:?}",
            self.model, self.found, self.expected
        )
    }
}

impl Error for GeometryMismatch {}

impl BunsenCause for GeometryMismatch {
    fn category(&self) -> BunsenErrorCategory {
        BunsenErrorCategory::Malformed
    }
}

/// How a Whisper checkpoint is read: by the layout its resource's `format`
/// names.
///
/// Chosen by the checkpoint resource's `format` when the hook is made for a
/// map: `OpenAI`'s `.pt` through the `PyTorch` reader, `transformers`'
/// `model.safetensors`, one file or shards, through the safetensors one.
/// Both scan to the same [`WhisperApiConfig`] and load the same
/// [`Whisper`] model; only the files' names and layout differ.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WhisperReader {
    /// `OpenAI`'s `.pt`: a `PyTorch` state dict under `model_state_dict`,
    /// with upstream's names. The reader for a checkpoint of no declared
    /// kind, and of any kind starting `pytorch`.
    #[default]
    Pytorch,

    /// `transformers`' `model.safetensors`, one file or shards with an
    /// index, with its names. The reader
    /// for any kind starting `safetensors`.
    Safetensors,
}

impl WhisperReader {
    /// The reader for a checkpoint of `kind`: `None` and
    /// [`PYTORCH`] are upstream's `.pt`; `safetensors…` is `transformers`'
    /// file, with the `store` feature; anything else has no reader here.
    ///
    /// # Errors
    /// [`Unsupported`](BunsenErrorCategory::Unsupported) naming the kind, and the
    /// feature when it is the one missing.
    pub fn for_kind(kind: Option<&str>) -> BunsenResult<Self> {
        match kind {
            None => Ok(Self::default()),
            Some(PYTORCH) => Ok(Self::default()),
            Some(kind) if kind.starts_with(SAFETENSORS) => Ok(Self::Safetensors),
            Some(kind) => Err(BunsenError::unsupported(format!(
                "no reader for a {kind:?} checkpoint; the Whisper kit reads PyTorch and safetensors checkpoints"
            ))),
        }
    }

    /// The config of the checkpoint in `loaded`, under [`CHECKPOINT`],
    /// scanned without loading its weights, `defaults` declaring what it does
    /// not record.
    ///
    /// # Errors
    /// [`Absent`](BunsenErrorCategory::Absent) when `loaded` has no checkpoint;
    /// the ecosystem's for files that are not a checkpoint of its layout
    /// ([`Malformed`](BunsenErrorCategory::Malformed), for the most
    /// part).
    pub fn config(
        self,
        loaded: &LoadedResourceSet,
        defaults: &WhisperScanDefaults,
    ) -> BunsenResult<WhisperApiConfig> {
        match self {
            Self::Pytorch => {
                openai_whisper::whisper_config_from_path(loaded.try_path(CHECKPOINT)?, defaults)
            }
            Self::Safetensors => transformers::whisper_config_from_headers(
                &SafetensorsCheckpoint::from_loaded(loaded, CHECKPOINT)?,
                defaults,
            ),
        }
    }

    /// The checkpoint in `loaded` as a model of `config`, placed under
    /// `policy`: the ecosystem's `load_whisper`.
    ///
    /// # Errors
    /// The ecosystem's.
    pub fn load(
        self,
        loaded: &LoadedResourceSet,
        config: &WhisperApiConfig,
        device: &Device,
        policy: crate::data::formats::LoadPolicy,
    ) -> BunsenResult<Whisper> {
        match self {
            Self::Pytorch => openai_whisper::load_whisper(loaded, config, device, policy),
            Self::Safetensors => transformers::load_whisper(loaded, config, device, policy),
        }
    }
}

/// How a Whisper pretrained is built: the reader for its checkpoint, and
/// the geometry the checkpoint must have.
///
/// The [`ConstructInit`] hook for the Whisper kit: from a resolved model to a
/// [`WhisperConstruct`]. [`plan`](ConstructInit::plan) scans the checkpoint,
/// checks it against the geometry the model promises, and applies the
/// vocabulary rule, all before anything but the checkpoint is brought
/// local; [`try_init`](ConstructInit::try_init) reads the checkpoint through
/// the reader and the vocabulary through the rank parser, and checks that
/// they agree. [`scan`](Self::scan) is the read-only half, for a listing
/// that wants the geometry without the weights. The checkpoint is the
/// map's [family](ResourceSet::family) under [`CHECKPOINT`]: one resource,
/// or an index and its shards.
///
/// [`for_resource_set`](ConstructInit::for_resource_set) chooses the hook
/// by the checkpoint resource's `format`, through [`WhisperReader::for_kind`]:
/// a `PyTorch` row gets the `.pt` reader, a safetensors row the safetensors
/// one, and a row of a kind neither reads is refused by name rather than
/// misread. A caller gets this with the deferred model the factory resolves and
/// never builds it.
#[derive(Clone, Debug)]
pub struct WhisperConstructConfig {
    /// How the checkpoint is read: which layout.
    pub reader: WhisperReader,

    /// What the scanned config declares that the file does not record (the
    /// head size, the front end and the token layout).
    pub defaults: WhisperScanDefaults,

    /// The geometry the checkpoint must scan to, overriding the one a row
    /// states. `None`, the default, expects the row's geometry when the model
    /// was named, and accepts whatever is found when it was given.
    pub expected: Option<WhisperGeometry>,
}

impl Default for WhisperConstructConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl WhisperConstructConfig {
    /// Upstream's `.pt` reader and scan defaults, expecting what the model
    /// promises.
    pub fn new() -> Self {
        Self {
            reader: WhisperReader::default(),
            defaults: WhisperScanDefaults::new(),
            expected: None,
        }
    }

    /// Sets the reader.
    pub fn with_reader(
        mut self,
        reader: WhisperReader,
    ) -> Self {
        self.reader = reader;
        self
    }

    /// Sets what the scanned config declares that the file does not record:
    /// another head size, say.
    pub fn with_scan_defaults(
        mut self,
        defaults: WhisperScanDefaults,
    ) -> Self {
        self.defaults = defaults;
        self
    }

    /// Sets the geometry the checkpoint must scan to, which wins over the
    /// one a row promises.
    pub fn with_expected(
        mut self,
        expected: Option<WhisperGeometry>,
    ) -> Self {
        self.expected = expected;
        self
    }

    /// The geometry `model` must scan to: the explicit one, else the one
    /// its row states ([`GEOMETRY`]), else none. A given bundle promises
    /// nothing.
    ///
    /// # Errors
    /// As [`BuildRef::stated`], when the row's geometry doesn't read as
    /// a [`WhisperGeometry`].
    pub fn try_geometry_for(
        &self,
        model: &BuildRef,
    ) -> BunsenResult<Option<WhisperGeometry>> {
        if self.expected.is_some() {
            return Ok(self.expected);
        }
        model.stated(GEOMETRY)
    }

    /// Scans the checkpoint in `loaded` for its config without loading its
    /// weights, and checks it against the geometry `model` promises.
    ///
    /// # Errors
    /// As [`WhisperReader::config`];
    /// [`Malformed`](BunsenErrorCategory::Malformed), with a
    /// [`GeometryMismatch`] cause naming both geometries, when the files at
    /// that name are not the model it claims to be.
    pub fn scan(
        &self,
        model: &BuildRef,
        loaded: &LoadedResourceSet,
    ) -> BunsenResult<WhisperApiConfig> {
        let cfg = self.reader.config(loaded, &self.defaults)?;
        self.check(model, &cfg.geometry())?;
        Ok(cfg)
    }

    /// Checks a scanned geometry against the one `model` promises.
    fn check(
        &self,
        model: &BuildRef,
        found: &WhisperGeometry,
    ) -> BunsenResult<()> {
        match self.try_geometry_for(model)? {
            Some(expected) if expected != *found => {
                Err(GeometryMismatch::new(model.id(), expected, *found).into())
            }
            _ => Ok(()),
        }
    }
}

/// The built-in catalog's template class of the multilingual Whisper
/// checkpoints: its presets are the `task` axis, `[transcribe]` and
/// `[translate]`.
pub const MULTILINGUAL_TEMPLATE_CLASS: &str = "openai/whisper/multilingual";

impl ConstructInit for WhisperConstructConfig {
    type Construct = WhisperConstruct;

    const KIT: &'static str = WHISPER_KIT;
    const RESOLVES_PRESETS: bool = true;

    fn applied_presets(
        construct: &Self::Construct
    ) -> Option<crate::data::catalog::presets::PresetSelection> {
        Some(construct.presets.clone())
    }

    /// The reader the checkpoint's `kind` names, through
    /// [`WhisperReader::for_kind`], expecting what the model promises. The
    /// checkpoint is the map's family under [`CHECKPOINT`]: one resource,
    /// or an index and shards, whose first resource's kind speaks for
    /// them. A checkpoint of a kind with no reader is refused by name.
    fn for_resource_set(map: &ResourceSet) -> BunsenResult<Self> {
        let family = map.family(CHECKPOINT);
        let Some(first) = family.resources.values().next() else {
            map.try_get(CHECKPOINT)?;
            unreachable!("an empty family is a missing key");
        };
        let reader = WhisperReader::for_kind(first.format.as_deref()).context(&first.slot)?;
        Ok(Self::new().with_reader(reader))
    }

    /// Scans the checkpoint, which comes local for it (every shard, when
    /// it is sharded), checks its geometry against the promised one, and
    /// settles the vocabulary: a map without one gets the one the
    /// checkpoint's layout selects; a map that declares one must declare
    /// that file, by name and digest, from wherever it serves it, unless
    /// the caller gave it, which is trusted.
    ///
    /// A vocabulary size that is not a Whisper layout is the checkpoint's
    /// fault, not the code's: it comes back as
    /// [`Constraint`](BunsenErrorCategory::Constraint)/[`User`](BunsenBlame::User),
    /// under a frame naming the model. A declared vocabulary the checkpoint
    /// does not select is [`Malformed`](BunsenErrorCategory::Malformed).
    fn plan(
        &self,
        model: &BuildRef,
        cache: &ResourceCache,
    ) -> BunsenResult<ResourceSet> {
        let map = model.to_resource_set();
        let checkpoint = map.family(CHECKPOINT);
        if checkpoint.is_empty() {
            map.try_get(CHECKPOINT)?;
        }
        let loaded = cache.load(&checkpoint)?;
        let cfg = self.scan(model, &loaded)?;

        let ids = *cfg
            .token_layout
            .policy_for_vocab(cfg.vocab_size)
            .blame_passed(BunsenBlame::User)
            .with_context(|| model.id())?
            .ids();
        let rule = WhisperVocabulary::for_layout(&ids).resource_set();
        match map.get(VOCABULARY).cloned() {
            None => map.fuse(rule, Fuse::Strict),
            Some(given) if given.name == GIVEN_NAMESPACE => Ok(map),
            Some(declared) => {
                // The same file, by name and digest: where a row's copy is
                // served from (a bundle, a mirror) is its own business.
                let selected = rule.try_get(VOCABULARY)?;
                if declared.file != selected.file || declared.sha256 != selected.sha256 {
                    return Err(BunsenError::malformed(format!(
                        "{}: declares the vocabulary {} but the checkpoint's layout selects {}",
                        map.name, declared.file, selected.file
                    )));
                }
                Ok(map)
            }
        }
    }

    /// Reads the checkpoint into a model at the precision it ships in, and
    /// the vocabulary, when there is one, into ranks the layout agrees
    /// with.
    ///
    /// A layout the checkpoint and the vocabulary disagree on is their
    /// fault, not the code's: it comes back as
    /// [`Constraint`](BunsenErrorCategory::Constraint)/[`User`](BunsenBlame::User),
    /// under a frame naming the model.
    fn try_init(
        &self,
        model: &BuildRef,
        loaded: &LoadedResourceSet,
        device: &Device,
        load: crate::data::formats::LoadPolicy,
    ) -> BunsenResult<Arc<WhisperConstruct>> {
        let cfg = self.reader.config(loaded, &self.defaults)?;
        // The files' precision (OpenAI's checkpoints ship f16), placed under
        // the policy, which may widen it after loading, as Whisper's models
        // are small.
        let whisper = self.reader.load(loaded, &cfg, device, load)?;
        let layout = cfg
            .token_layout
            .policy_for_vocab(cfg.vocab_size)
            .blame_passed(BunsenBlame::User)
            .with_context(|| model.id())?;
        // A model no row describes takes its family's presets by its layout:
        // a multilingual one the `multilingual` family's task axis.
        let family = if layout.ids().is_multilingual() {
            crate::data::catalog::ProcessCatalog::get()?
                .template_presets(MULTILINGUAL_TEMPLATE_CLASS)?
        } else {
            ResolvedPresetSet::default()
        };
        let policy = resolve_ref_presets(&WhisperPolicy::default(), model, &family)?;
        let mut construct = WhisperConstruct::new(whisper, layout)
            .with_policy(policy.config.clone(), policy.applied());
        if let Some(part) = loaded.get(VOCABULARY) {
            construct = construct.with_ranks(TiktokenRanks::load(&part.path)?);
        }
        construct
            .try_validate()
            .blame_passed(BunsenBlame::User)
            .with_context(|| model.id())?;
        Ok(Arc::new(construct))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        kits::speech::asr::whisper::{
            driver::{
                WhisperEngineConfig,
                WhisperTask,
            },
            pretrained::default_whisper_factory,
        },
    };

    fn policy(
        spec: &str
    ) -> BunsenResult<crate::kits::support::model_config::ResolvedPresets<WhisperPolicy>> {
        default_whisper_factory()?.resolve_presets(spec, &WhisperPolicy::default())
    }

    /// The multilingual rows transcribe by default and translate by name;
    /// the English-only rows and `large-v3-turbo` have no `task` axis; any
    /// other field is the lookup's patch.
    #[test]
    fn test_the_task_axis() {
        let small = policy("openai/small").unwrap();
        assert_eq!(small.presets, ["transcribe"]);
        assert_eq!(small.config, WhisperPolicy::default());

        let translate = policy("openai/small[translate]{beam_size: 1}").unwrap();
        assert_eq!(translate.presets, ["translate"]);
        assert_eq!(translate.config.task, WhisperTask::Translate);
        assert_eq!(translate.config.beam_size, 1);

        for row in ["openai/tiny.en", "openai/large-v3-turbo"] {
            assert!(policy(row).unwrap().presets.is_empty(), "{row}");
            ErrorMatcher::absent()
                .message_contains("no preset `translate`")
                .assert_err(&policy(&format!("{row}[translate]")));
        }
        assert_eq!(policy("large").unwrap().presets, ["transcribe"]);
    }

    /// A policy sets the driver's decode fields, and leaves the rest of its
    /// search alone.
    #[test]
    fn test_with_policy() {
        let policy = WhisperPolicy {
            task: WhisperTask::Translate,
            language: Some("de".to_string()),
            timestamps: true,
            beam_size: 3,
            max_tokens: 100,
            condition_on_previous_text: false,
            fallback: false,
        };
        let base = WhisperEngineConfig::new();
        let c = base.clone().with_policy(&policy);
        assert_eq!(c.task, WhisperTask::Translate);
        assert_eq!(c.language.as_deref(), Some("de"));
        assert!(c.timestamps);
        assert_eq!(c.search.beam_size, 3);
        assert_eq!(c.search.temperature, base.search.temperature);
        assert_eq!(c.max_tokens, 100);
        assert!(!c.condition_on_previous_text);
        assert_eq!(
            c.fallback,
            crate::kits::speech::asr::whisper::WhisperFallbackConfig::new()
        );
        assert_eq!(
            base.with_policy(&WhisperPolicy::default()).fallback,
            crate::kits::speech::asr::whisper::WhisperFallbackConfig::upstream()
        );
    }

    mod reader {
        use super::*;
        use crate::{
            data::builds::DeferredBuild,
            errors::testing::ErrorMatcher,
        };

        /// The checkpoint's `kind` chooses the reader when the hook is chosen,
        /// before its file is opened: an unlabeled or `PyTorch` one gets the
        /// `.pt` reader, a safetensors one the safetensors reader (with its
        /// feature; refused naming the feature without), and a kind neither
        /// reads is refused by name.
        #[test]
        fn test_the_kind_chooses_the_reader() {
            let mut map = ResourceSet::given("mine", CHECKPOINT, "/no/such/model.safetensors");
            let hook = WhisperConstructConfig::for_resource_set(&map).unwrap();
            assert!(matches!(hook.reader, WhisperReader::Pytorch));

            map.resources.get_mut(CHECKPOINT).unwrap().format = Some(PYTORCH.to_string());
            let hook = WhisperConstructConfig::for_resource_set(&map).unwrap();
            assert!(matches!(hook.reader, WhisperReader::Pytorch));

            map.resources.get_mut(CHECKPOINT).unwrap().format = Some(SAFETENSORS.to_string());
            {
                let hook = WhisperConstructConfig::for_resource_set(&map).unwrap();
                assert!(matches!(hook.reader, WhisperReader::Safetensors));
                assert!(
                    DeferredBuild::<WhisperConstructConfig>::from_resource_set(map.clone()).is_ok()
                );
            }

            // A sharded family under the key: its first resource speaks.
            let mut sharded = ResourceSet::new("sharded");
            for key in ["checkpoint.00001", "checkpoint.00002", "checkpoint.index"] {
                let mut r = crate::data::resources::Resource::given(key, format!("/no/such/{key}"));
                r.format = Some(if key.ends_with("index") {
                    crate::data::resources::SAFETENSORS_INDEX.to_string()
                } else {
                    SAFETENSORS.to_string()
                });
                sharded.insert(r);
            }
            assert!(matches!(
                WhisperConstructConfig::for_resource_set(&sharded)
                    .unwrap()
                    .reader,
                WhisperReader::Safetensors
            ));

            map.resources.get_mut(CHECKPOINT).unwrap().format = Some("burnpack".to_string());
            ErrorMatcher::unsupported()
                .frame_contains("checkpoint")
                .display_contains("checkpoint: no reader for a \"burnpack\"")
                .assert_err(&WhisperConstructConfig::for_resource_set(&map));
            ErrorMatcher::unsupported().assert_err(
                &DeferredBuild::<WhisperConstructConfig>::from_resource_set(map),
            );

            ErrorMatcher::absent().assert_err(&WhisperConstructConfig::for_resource_set(
                &ResourceSet::new("empty"),
            ));
        }
    }
}
