//! The construct hook of a `transformers` language model.
use alloc::{
    format,
    sync::Arc,
    vec,
    vec::Vec,
};
use core::fmt::Debug;
use std::path::Path;

use burn::{
    config::Config,
    store::{
        BurnpackStore,
        ModuleSnapshot,
        burn_pack::Tensor as PackTensor,
    },
    tensor::{
        Device,
        FloatDType,
    },
};

use crate::{
    blocks::transformers::models::language_decoder::LmDecoderModel,
    burner::{
        descriptors::dtype_from_str,
        module::{
            ModuleInit,
            Rekey,
        },
    },
    data::{
        builds::{
            BuildFactory,
            BuildProvider,
            BuildRef,
            CONFIG,
            ConstructInit,
        },
        catalog::{
            ProcessCatalog,
            presets::ResolvedPresetSet,
        },
        formats::{
            LoadPolicy,
            NamedTensorsApplied,
            header_tensors,
            read_checkpoint_headers,
            try_tensors_fit,
        },
        resources::{
            LoadedResourceSet,
            ResourceCache,
            ResourceSet,
            SAFETENSORS,
            SAFETENSORS_INDEX,
        },
    },
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
        ResultContext,
        WithOkOrPanic,
    },
    kits::support::{
        construct::{
            GENERATION_CONFIG,
            LmConstruct,
            LmPolicy,
            TOKENIZER_CONFIG,
        },
        interop::{
            check_lm_rekeyed,
            load_checkpoint_as,
            load_lm_rekeyed,
        },
        model_config::resolve_ref_presets,
        pretrained::{
            ProbeSpec,
            probe_loaded,
        },
        transformers::interop::{
            TransformersConfigJson,
            config_from_path,
            lm_max_positions,
        },
    },
};

/// A language-model kit whose pretrained is a `transformers` checkpoint: its
/// safetensors (one file or shards) under [`CHECKPOINT`](Self::CHECKPOINT),
/// read into the geometry its `config.json` gives; built as an [`LmConstruct`]
/// with the positions the `config.json` says it was trained on (its
/// `text_config`'s, where it has one), an [`LmPolicy`] from the ref's presets
/// over the probed ones, and every file of the checkpoint by its key.
///
/// One impl is one loader: a kit that reads several upstream layouts into
/// one contract has one per layout, sharing the kit's [`KIT`](Self::KIT)
/// and config (the `attention_lm` kit's Llama, Qwen3 and `OLMoE` loaders).
/// What tells such loaders apart is this trait's: the config, the model, the
/// layout's interop rungs (its `config.json` conversion and its tensor
/// loader) and probes, and its catalog facts (its contract and default row,
/// which [`default_lm_providers`] and [`default_lm_factory`] serve).
/// [`load`](Self::load), a checkpoint's whole load, is the same for every
/// loader. Its weights' converted copy, where the cache keeps one, is the
/// built model as a burnpack, loaded into the model `config.json` builds.
/// Each loader's construct config implements it, and is its
/// [`ConstructInit`] hook by a blanket impl. The hook reads `config.json`
/// once, through
/// [`config_from_path`](crate::kits::support::transformers::interop::config_from_path).
///
/// A kit whose model is an [`LmDecoderModel`] implements the narrower
/// [`TransformersLmDecoderKit`] (its rung is a rekey), and has this trait by
/// a blanket impl; a kit of another model (Mllama's) implements this one.
pub trait TransformersLmKit: Default {
    /// The kit's name ([`ConstructInit::KIT`]).
    const KIT: &'static str;

    /// The loader's name, in errors: its upstream layout's (`"Qwen3"`).
    const NAME: &'static str;

    /// The checkpoint's key in the resource set.
    const CHECKPOINT: &'static str;

    /// The build-catalog contract the kit's loader implements, by its name
    /// in the built-in catalog's `$contracts` (`"qwen3-lm"`): the kit's
    /// `catalog:` rows are its builds ([`default_lm_providers`]).
    const CATALOG_CONTRACT: &'static str;

    /// The row [`default_lm_factory`] loads when a caller names none
    /// (`"qwen/qwen3/qwen3-0.6b"`).
    const DEFAULT_MODEL: &'static str;

    /// The model's config.
    type Config: 'static + Config + Debug + Clone + ModuleInit<Self::Model>;

    /// The model.
    type Model: burn::module::Module;

    /// The config of a parsed `config.json`: the kit's
    /// `interop::transformers` conversion.
    ///
    /// # Errors
    /// The kit's: a file that does not describe its model.
    fn config(c: &TransformersConfigJson) -> BunsenResult<Self::Config>;

    /// Loads tensors named as the kit's checkpoint into `model`, built from
    /// `config`: every floating tensor in `dtype` (a load policy's
    /// resolution, [`LoadPolicy::resolve`]), or, with `None`, in the dtype
    /// `model` was built in. A freshly built model's parameters are lazy, so
    /// they are never materialized in the build dtype first.
    ///
    /// # Errors
    /// The kit's: as [`Rekey::load`](crate::burner::module::Rekey::load).
    fn load_tensors(
        config: &Self::Config,
        model: &mut Self::Model,
        tensors: Vec<PackTensor>,
        dtype: Option<FloatDType>,
    ) -> BunsenResult<NamedTensorsApplied>;

    /// A checkpoint's tensors, `tensors` (names, dtypes and shapes, no data:
    /// [`header_tensors`](crate::data::formats::header_tensors)), held to
    /// `model`, built from `config` and not loaded, as
    /// [`load_tensors`](Self::load_tensors) would load them
    /// ([`Rekey::check_load`](crate::burner::module::Rekey::check_load)):
    /// what [`check_header`] checks a checkpoint by.
    ///
    /// # Errors
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
    /// kit whose loader is not checked so (the default); as
    /// [`Rekey::check_load`](crate::burner::module::Rekey::check_load).
    fn check_tensors(
        config: &Self::Config,
        model: &Self::Model,
        tensors: Vec<PackTensor>,
    ) -> BunsenResult<NamedTensorsApplied> {
        let _ = (config, model, tensors);
        Err(BunsenError::unsupported(format!(
            "{}: no header check of its checkpoints",
            Self::NAME
        )))
    }

    /// The presets of a checkpoint no row describes (a given resource set's),
    /// as the catalog builder probes a row's. By default, its
    /// `generation_config.json`, when it has one (the stop tokens and
    /// sampling), and the chat template its `tokenizer_config.json` holds,
    /// probed into the base ([`default_lm_probes`]).
    ///
    /// # Errors
    /// As [`probe_loaded`].
    fn probed(loaded: &LoadedResourceSet) -> BunsenResult<ResolvedPresetSet> {
        probe_loaded(loaded, &default_lm_probes(), &ResolvedPresetSet::default())
    }

    /// The model of `loaded`'s checkpoint (its [`CHECKPOINT`](Self::CHECKPOINT),
    /// one file or shards), built from `config` and loaded by
    /// [`load_tensors`](Self::load_tensors): every floating tensor in the
    /// stored dtype where `policy` and the device allow it, never f16, whose
    /// range a bf16-trained model's activations exceed.
    ///
    /// # Errors
    /// As [`load_checkpoint_as`]: when the files can't be read; as
    /// [`LoadPolicy::resolve`], the config's
    /// [`try_init`](ModuleInit::try_init), and
    /// [`load_tensors`](Self::load_tensors).
    fn load(
        loaded: &LoadedResourceSet,
        config: &Self::Config,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<Self::Model> {
        load_checkpoint_as(
            loaded,
            Self::CHECKPOINT,
            config,
            device,
            policy,
            |d| d != FloatDType::F16,
            |model, tensors, dtype| Self::load_tensors(config, model, tensors, Some(dtype)),
        )
    }
}

/// A [`TransformersLmKit`] whose model is an [`LmDecoderModel`]: its rungs
/// are its `config.json` conversion, its rekey, and its probes; the
/// [`TransformersLmKit`] is a blanket impl over them, which loads
/// ([`load_lm_rekeyed`]) and checks ([`check_lm_rekeyed`]) a checkpoint
/// under the rekey.
pub trait TransformersLmDecoderKit: Default {
    /// The kit's name ([`TransformersLmKit::KIT`]).
    const KIT: &'static str;

    /// The loader's name, in errors ([`TransformersLmKit::NAME`]).
    const NAME: &'static str;

    /// The checkpoint's key in the resource set
    /// ([`TransformersLmKit::CHECKPOINT`]).
    const CHECKPOINT: &'static str;

    /// The build-catalog contract the kit's loader implements
    /// ([`TransformersLmKit::CATALOG_CONTRACT`]).
    const CATALOG_CONTRACT: &'static str;

    /// The row the kit's factory loads when a caller names none
    /// ([`TransformersLmKit::DEFAULT_MODEL`]).
    const DEFAULT_MODEL: &'static str;

    /// The model's config.
    type Config: 'static + Config + Debug + Clone + ModuleInit<LmDecoderModel>;

    /// The config of a parsed `config.json`: the kit's
    /// `interop::transformers` conversion ([`TransformersLmKit::config`]).
    ///
    /// # Errors
    /// The kit's: a file that does not describe its model.
    fn config(c: &TransformersConfigJson) -> BunsenResult<Self::Config>;

    /// The checkpoint's state-dict names onto the module paths of `model`,
    /// built from `config`: the kit's `interop::transformers` rekey, which
    /// `model`'s canonical keys follow.
    fn rekey(
        config: &Self::Config,
        model: &LmDecoderModel,
    ) -> Rekey;

    /// The probes [`TransformersLmKit::probed`] runs over a checkpoint's
    /// files, each into its slot. By default, [`default_lm_probes`].
    fn probes() -> Vec<ProbeSpec> {
        default_lm_probes()
    }

    /// The presets [`probes`](Self::probes) lay what they find over: the
    /// family's. By default, none.
    ///
    /// # Errors
    /// The kit's: a family's presets that do not resolve.
    fn probe_family() -> BunsenResult<ResolvedPresetSet> {
        Ok(ResolvedPresetSet::default())
    }
}

impl<K: TransformersLmDecoderKit> TransformersLmKit for K {
    type Config = <K as TransformersLmDecoderKit>::Config;
    type Model = LmDecoderModel;

    const CATALOG_CONTRACT: &'static str = <K as TransformersLmDecoderKit>::CATALOG_CONTRACT;
    const CHECKPOINT: &'static str = <K as TransformersLmDecoderKit>::CHECKPOINT;
    const DEFAULT_MODEL: &'static str = <K as TransformersLmDecoderKit>::DEFAULT_MODEL;
    const KIT: &'static str = <K as TransformersLmDecoderKit>::KIT;
    const NAME: &'static str = <K as TransformersLmDecoderKit>::NAME;

    fn config(c: &TransformersConfigJson) -> BunsenResult<Self::Config> {
        <K as TransformersLmDecoderKit>::config(c)
    }

    /// [`load_lm_rekeyed`] under the kit's
    /// [`rekey`](TransformersLmDecoderKit::rekey).
    fn load_tensors(
        config: &Self::Config,
        model: &mut LmDecoderModel,
        tensors: Vec<PackTensor>,
        dtype: Option<FloatDType>,
    ) -> BunsenResult<NamedTensorsApplied> {
        let rekey = K::rekey(config, model);
        load_lm_rekeyed(model, tensors, rekey, dtype)
    }

    /// [`check_lm_rekeyed`] under the kit's
    /// [`rekey`](TransformersLmDecoderKit::rekey).
    fn check_tensors(
        config: &Self::Config,
        model: &LmDecoderModel,
        tensors: Vec<PackTensor>,
    ) -> BunsenResult<NamedTensorsApplied> {
        check_lm_rekeyed(model, tensors, K::rekey(config, model))
    }

    /// The kit's [`probes`](TransformersLmDecoderKit::probes) over its
    /// [`probe_family`](TransformersLmDecoderKit::probe_family).
    fn probed(loaded: &LoadedResourceSet) -> BunsenResult<ResolvedPresetSet> {
        probe_loaded(loaded, &K::probes(), &K::probe_family()?)
    }
}

/// The probes of a `transformers` language model's files most kits run: its
/// `generation_config.json`, when it has one (the stop tokens and sampling),
/// and the chat template its `tokenizer_config.json` holds, when it has one;
/// each into the base.
pub fn default_lm_probes() -> Vec<ProbeSpec> {
    vec![
        ProbeSpec::into_base("generation_config", GENERATION_CONFIG),
        ProbeSpec::into_base("chat_template", TOKENIZER_CONFIG),
    ]
}

/// The kit `K`'s compiled-in providers: the built-in catalog's provider of
/// its [`CATALOG_CONTRACT`](TransformersLmKit::CATALOG_CONTRACT), over the
/// builds of that contract in the process catalog (the kit's `catalog:`
/// rows).
pub fn default_lm_providers<K: TransformersLmKit>() -> Vec<Arc<dyn BuildProvider>> {
    vec![Arc::new(ProcessCatalog::expect_provider(
        K::CATALOG_CONTRACT,
    ))]
}

/// The kit `K`'s factory over [`default_lm_providers`], building through
/// `K` (its [`ConstructInit`] hook).
///
/// [`load_construct`](BuildFactory::load_construct) with
/// `"[provider:]name"` is the whole pathway from a name to the kit's
/// [`LmConstruct`]; [`DEFAULT_MODEL`](TransformersLmKit::DEFAULT_MODEL) is
/// the row a caller that names none loads.
///
/// # Panics
/// When two of the defaults share a name: a bunsen bug, which each kit's tests
/// rule out.
pub fn default_lm_factory<K: TransformersLmKit>() -> BuildFactory<K> {
    BuildFactory::new()
        .try_with_providers(default_lm_providers::<K>())
        .ok_or_panic()
}

/// What loading `map`'s checkpoint into the kit `K`'s model would do,
/// checked from the checkpoint's headers alone: `map`'s `config.json`
/// brought local, the model it gives built on `device` and not loaded (its
/// lazy parameters never allocated), each of the checkpoint's files' headers
/// read without bringing the file local (a range request each,
/// [`read_checkpoint_headers`]), and the tensors they describe held to the
/// model as the kit's loader would load them
/// ([`TransformersLmKit::check_tensors`]).
///
/// So a checkpoint too large for the machine is checked for every tensor
/// claimed, every parameter loaded, and every shape right.
///
/// # Errors
/// As the cache's load of `config.json`, the kit's config conversion,
/// [`read_checkpoint_headers`] and [`TransformersLmKit::check_tensors`];
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) for a
/// map without a `config.json`, or a tensor of an element type bunsen does
/// not name.
pub fn check_header<K: TransformersLmKit>(
    map: &ResourceSet,
    cache: &ResourceCache,
    device: &Device,
) -> BunsenResult<NamedTensorsApplied> {
    let config = ResourceSet::new(map.name.clone()).with_resource(map.try_get(CONFIG)?.clone());
    let (config, _) = read_config::<K>(&cache.load(&config)?)?;
    let model: K::Model = config.try_init(device)?;
    let tensors = read_checkpoint_headers(cache, map, K::CHECKPOINT)?
        .into_iter()
        .map(|(name, entry)| {
            let dtype = dtype_from_str(&entry.dtype)
                .or_category_with(BunsenErrorCategory::Malformed, || {
                    format!("{name}: a tensor of {}", entry.dtype)
                })?;
            Ok((name, dtype, entry.shape))
        })
        .collect::<BunsenResult<Vec<_>>>()?;
    K::check_tensors(&config, &model, header_tensors(tensors))
}

impl<K: TransformersLmKit> ConstructInit for K {
    type Construct = LmConstruct<K::Model>;

    const KIT: &'static str = K::KIT;
    const RESOLVES_PRESETS: bool = true;

    fn applied_presets(
        construct: &Self::Construct
    ) -> Option<crate::data::catalog::presets::PresetSelection> {
        Some(construct.presets.clone())
    }

    /// The hook for a safetensors checkpoint.
    fn for_resource_set(map: &ResourceSet) -> BunsenResult<Self> {
        let index = format!("{}.index", K::CHECKPOINT);
        let checkpoint = match map.get(&index) {
            Some(index) => index,
            None => map.try_get(K::CHECKPOINT)?,
        };
        match checkpoint.format.as_deref() {
            Some(SAFETENSORS | SAFETENSORS_INDEX) => Ok(Self::default()),
            other => Err(crate::kits::support::pretrained::unsupported_kind(
                K::NAME,
                "checkpoint",
                other,
            )),
        }
    }

    fn try_init(
        &self,
        model: &BuildRef,
        loaded: &LoadedResourceSet,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<Arc<LmConstruct<K::Model>>> {
        let (config, max_positions) = read_config::<K>(loaded)?;
        let lm = K::load(loaded, &config, device, policy)?;
        bundle::<K>(model, loaded, lm, max_positions)
    }

    /// The checkpoint: the one file, or the index and its shards.
    fn converted_weights(
        &self,
        map: &ResourceSet,
    ) -> Option<ResourceSet> {
        let weights = map.family(K::CHECKPOINT);
        (!weights.resources.is_empty()).then_some(weights)
    }

    /// The model built from `config.json`, its weights the burnpack at
    /// `path`, every parameter of the model in it.
    fn try_init_converted(
        &self,
        model: &BuildRef,
        loaded: &LoadedResourceSet,
        path: &Path,
        device: &Device,
        _policy: LoadPolicy,
    ) -> BunsenResult<Arc<LmConstruct<K::Model>>> {
        let (config, max_positions) = read_config::<K>(loaded)?;
        let mut lm: K::Model = config.try_init(device)?;
        let mut store = BurnpackStore::from_file(path).auto_extension(false);
        let result = lm
            .load_from(&mut store)
            .or_category_with(BunsenErrorCategory::Malformed, || {
                format!("cannot read {}", path.display())
            })?;
        try_tensors_fit(
            result.errors,
            result.missing.into_iter().map(|(path, _)| path),
        )
        .with_context(|| format!("loading {} into the {} model", path.display(), K::NAME))?;
        bundle::<K>(model, loaded, lm, max_positions)
    }

    fn save_converted(
        &self,
        construct: &LmConstruct<K::Model>,
        path: &Path,
    ) -> BunsenResult<()> {
        let mut store = BurnpackStore::from_file(path)
            .auto_extension(false)
            .overwrite(true);
        construct
            .model
            .save_into(&mut store)
            .or_category_with(BunsenErrorCategory::Sys, || {
                format!("write {}", path.display())
            })
    }
}

/// The model config and the trained positions of `loaded`'s `config.json`.
pub(super) fn read_config<K: TransformersLmKit>(
    loaded: &LoadedResourceSet
) -> BunsenResult<(K::Config, Option<usize>)> {
    let Some(part) = loaded.get(CONFIG) else {
        return Err(BunsenError::malformed(format!(
            "a {} checkpoint without a config.json",
            K::NAME
        ))
        .context(&loaded.map.name));
    };
    config_from_path(&part.path, |c| Ok((K::config(c)?, lm_max_positions(c))))
}

/// The construct of a built model: its positions, its policy (the ref's
/// presets over the probed), and every file of `loaded` by its key.
fn bundle<K: TransformersLmKit>(
    model: &BuildRef,
    loaded: &LoadedResourceSet,
    lm: K::Model,
    max_positions: Option<usize>,
) -> BunsenResult<Arc<LmConstruct<K::Model>>> {
    let policy = resolve_ref_presets(&LmPolicy::default(), model, &K::probed(loaded)?)?;
    let mut bundle = LmConstruct::new(lm)
        .with_max_positions(max_positions)
        .with_policy(policy.config.clone(), policy.applied());
    for (key, part) in &loaded.parts {
        bundle = bundle.with_file(key, &part.path);
    }
    Ok(Arc::new(bundle))
}
