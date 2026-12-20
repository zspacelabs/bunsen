//! The pretrained pathway the image kits share: timm's and Ultralytics'.

use alloc::{
    boxed::Box,
    format,
    sync::Arc,
    vec,
    vec::Vec,
};
use core::fmt::Debug;
use std::path::Path;

use burn::tensor::Device;

use crate::{
    data::{
        builds::{
            BuildFactory,
            BuildProvider,
            BuildRef,
            CONFIG,
            ConstructInit,
            GEOMETRY,
            KitFactory,
            kit_named,
        },
        catalog::ProcessCatalog,
        formats::LoadPolicy,
        resources::{
            LoadedResourceSet,
            ResourceCache,
            ResourceSet,
        },
    },
    errors::{
        BunsenError,
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
    kits::images::support::{
        card::{
            ImageModelCard,
            ImageModelConstruct,
        },
        dense::ImageDensePredictor,
        timm::interop::{
            TimmModelConfigMirror,
            timm_model_config_from_path,
        },
    },
};

/// An image family's policy config, which its rows state (and a timm hub
/// repo can fill), and the family's checkpoint reader: what
/// [`ImageConstructConfig`] needs of a kit.
pub trait ImageKitContract:
    Clone + Debug + serde::de::DeserializeOwned + Send + Sync + 'static
{
    /// The model the config builds.
    type Model;

    /// The kit's name: its rows' `kit` tag.
    const KIT: &'static str;

    /// The build-catalog contract its builds are of (`resnet-classifier`):
    /// whose template classes name the architectures it builds
    /// ([`catalog_architectures`](crate::data::catalog::catalog_architectures)).
    const CATALOG_CONTRACT: &'static str;

    /// The kit's construct config, by name, for its errors.
    const CONSTRUCT: &'static str;

    /// The classes of the model's head, which the card's labels must name;
    /// `None` for a model with no class head (a depth estimator).
    fn num_classes(&self) -> Option<usize>;

    /// The config of a timm `config.json`: its architecture's class's geometry,
    /// with its classes, pool and input onto it. By default, refused: a kit
    /// whose models no timm hub repo holds, whose rows state their geometry.
    ///
    /// # Errors
    /// The kit's: an architecture it doesn't build, a setting it can't take;
    /// by default, [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported).
    fn from_timm_config(config: &TimmModelConfigMirror) -> BunsenResult<Self> {
        Err(BunsenError::unsupported(format!(
            "the {} kit reads no timm `config.json` (architecture `{}`): its rows state their \
             geometry",
            Self::KIT,
            config.architecture
        )))
    }

    /// `self`, an architecture's geometry (a build's template class's), with
    /// a timm `config.json`'s per-weights settings onto it: its classes, its
    /// pool, and for the kits that take one, its input size. By default,
    /// refused, as [`from_timm_config`](Self::from_timm_config) is: a kit
    /// with timm rows implements both.
    ///
    /// # Errors
    /// The kit's: a setting it can't take; by default,
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported).
    fn try_with_timm_config(
        self,
        config: &TimmModelConfigMirror,
    ) -> BunsenResult<Self> {
        Err(BunsenError::unsupported(format!(
            "the {} kit reads no timm `config.json` (architecture `{}`): its rows state their \
             geometry",
            Self::KIT,
            config.architecture
        )))
    }

    /// The config of a build's `config.json` (its [`CONFIG`] resource, at
    /// `path`), over `stated`, the geometry the build states, when it states
    /// one. By default, a timm `config.json`:
    /// [`try_with_timm_config`](Self::try_with_timm_config) onto the stated
    /// geometry, else [`from_timm_config`](Self::from_timm_config). A kit
    /// whose rows bind another ecosystem's `config.json` reads it here.
    ///
    /// # Errors
    /// As [`timm_model_config_from_path`] and the two conversions; the
    /// kit's, for its own file.
    fn try_from_config_file(
        path: &Path,
        stated: Option<Self>,
    ) -> BunsenResult<Self> {
        let timm = timm_model_config_from_path(path)?;
        match stated {
            Some(config) => config.try_with_timm_config(&timm),
            None => Self::from_timm_config(&timm),
        }
    }

    /// The model of `loaded`'s checkpoint, built from `config`.
    ///
    /// # Errors
    /// The kit's loader's.
    fn load(
        loaded: &LoadedResourceSet,
        config: &Self,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<Self::Model>;

    /// The card the build's resources and arguments state, completed by the
    /// kit: what the generic reading of a build cannot know (a detector's
    /// decode, labels in a format of the kit's). By default, as read.
    ///
    /// # Errors
    /// The kit's: a resource that does not read.
    fn finish_card(
        &self,
        card: ImageModelCard,
        _loaded: &LoadedResourceSet,
    ) -> BunsenResult<ImageModelCard> {
        Ok(card)
    }
}

/// How an image family's pretrained is built: the config the model is
/// initialised from before the checkpoint is read into it.
///
/// The [`ConstructInit`] hook of every image classification and dense
/// prediction kit
/// (`SKNetConstructConfig` is `ImageConstructConfig<SKNetContractConfig>`). It
/// builds the family's model from the config, reads the checkpoint into it
/// ([`ImageKitContract::load`]), and reads the build's [`ImageModelCard`]:
/// its eval transform and labels, checked against the head.
///
/// The config comes from [`with_config`](Self::with_config), which wins and
/// is what a given path needs; else from the geometry the build states;
/// else, for a timm hub repo, from its `config.json`
/// ([`ImageKitContract::from_timm_config`]).
#[derive(Clone, Debug)]
pub struct ImageConstructConfig<C> {
    /// The config to build from, overriding the build's.
    pub config: Option<C>,
}

impl<C> Default for ImageConstructConfig<C> {
    fn default() -> Self {
        Self { config: None }
    }
}

impl<C: ImageKitContract> ImageConstructConfig<C> {
    /// Builds from the build's config.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the config to build from, which wins over the build's.
    pub fn with_config(
        mut self,
        config: C,
    ) -> Self {
        self.config = Some(config);
        self
    }

    /// The config `model` is built from: the explicit one, else, when the
    /// build binds a `config.json`, the kit's reading of it over the geometry
    /// the build states ([`ImageKitContract::try_from_config_file`]: for a
    /// timm row, its template class's geometry with the file's per-weights
    /// settings onto it, else the file's architecture's), else the stated
    /// geometry.
    ///
    /// # Errors
    /// As [`ImageKitContract::try_from_config_file`];
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause ([`Rule::Missing`] on `config`), when there
    /// is none: a given checkpoint needs [`with_config`](Self::with_config).
    pub fn config_for(
        &self,
        model: &BuildRef,
        loaded: Option<&LoadedResourceSet>,
    ) -> BunsenResult<C> {
        if let Some(config) = &self.config {
            return Ok(config.clone());
        }
        let stated = model.stated(GEOMETRY)?;
        if let Some(file) = loaded.and_then(|l| l.get(CONFIG)) {
            return C::try_from_config_file(&file.path, stated);
        }
        if let Some(config) = stated {
            return Ok(config);
        }
        Err(
            BunsenError::from(ConstraintError::new(C::CONSTRUCT, "config", Rule::Missing)).context(
                format!(
                    "{}: states no geometry and has no `config.json`; a given checkpoint \
                     needs `with_config`",
                    model.id()
                ),
            ),
        )
    }
}

impl<C: ImageKitContract> ConstructInit for ImageConstructConfig<C> {
    type Construct = ImageModelConstruct<C::Model>;

    const KIT: &'static str = C::KIT;

    /// Every row is a timm checkpoint; the config comes at construction.
    fn for_resource_set(_map: &ResourceSet) -> BunsenResult<Self> {
        Ok(Self::new())
    }

    /// Initialises the config's model, reads the checkpoint into it, and
    /// reads the build's card, checked against the head.
    fn try_init(
        &self,
        model: &BuildRef,
        loaded: &LoadedResourceSet,
        device: &Device,
        load: LoadPolicy,
    ) -> BunsenResult<Arc<Self::Construct>> {
        let config = self.config_for(model, Some(loaded))?;
        let card = config.finish_card(ImageModelCard::try_from_build(model, loaded)?, loaded)?;
        let card = match config.num_classes() {
            Some(n_classes) => card
                .try_for_classes(n_classes)
                .with_context(|| format!("{}'s labels", model.id()))?,
            None => card,
        };
        let model = C::load(loaded, &config, device, load)?;
        Ok(Arc::new(ImageModelConstruct { model, card }))
    }
}

/// One dense prediction kit's pretrained pathway, type-erased: a
/// [`KitFactory`] that loads its checkpoints as any kit's
/// [`ImageDensePredictor`]. A detection, segmentation or depth kit's
/// factory is one; each task's table lists its kits
/// ([`detector_kit_factories`](crate::kits::images::detection::pretrained::detector_kit_factories),
/// [`segmenter_kit_factories`](crate::kits::images::segmentation::pretrained::segmenter_kit_factories),
/// [`depth_kit_factories`](crate::kits::images::depth::pretrained::depth_kit_factories)).
pub trait DensePredictorKitFactory: KitFactory {
    /// The checkpoint `name`, loaded on `device` under `policy`: the model as
    /// any kit's dense predictor, and its card.
    ///
    /// # Errors
    /// As [`BuildFactory::load_construct`].
    fn load(
        &self,
        name: &str,
        cache: &ResourceCache,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<(Box<dyn ImageDensePredictor>, ImageModelCard)>;
}

impl<C> DensePredictorKitFactory for BuildFactory<ImageConstructConfig<C>>
where
    C: ImageKitContract,
    C::Model: ImageDensePredictor + Clone + 'static,
{
    fn load(
        &self,
        name: &str,
        cache: &ResourceCache,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<(Box<dyn ImageDensePredictor>, ImageModelCard)> {
        let construct = Arc::unwrap_or_clone(self.load_construct(name, cache, device, policy)?);
        Ok((Box::new(construct.model), construct.card))
    }
}

/// The kit a checkpoint name loads through, among `kits`: the one whose
/// catalog names it ([`kit_named`]); else the first, whose factory then says
/// what it is missing.
///
/// # Panics
/// When `kits` is empty.
pub fn dense_kit_for<'k>(
    kits: &'k [Box<dyn DensePredictorKitFactory>],
    name: &str,
) -> &'k dyn DensePredictorKitFactory {
    kit_named(kits, name).unwrap_or_else(|| kits.first().expect("a dense kit").as_ref())
}

/// A timm image kit's compiled-in providers: the built-in catalog's
/// provider of `catalog_contract` (the kit's `catalog:` rows).
pub fn timm_providers(catalog_contract: &str) -> Vec<Arc<dyn BuildProvider>> {
    vec![Arc::new(ProcessCatalog::expect_provider(catalog_contract))]
}

/// Test helpers for the timm image kits' pretrained pathways: the audits
/// every kit's provider tests run.
///
/// This module exists with the `testing` feature, and in bunsen's own unit
/// tests.
#[cfg(any(test, feature = "testing"))]
pub mod testing {
    use alloc::{
        collections::BTreeMap,
        string::{
            String,
            ToString,
        },
        vec::Vec,
    };

    use super::{
        ImageConstructConfig,
        ImageKitContract,
    };
    use crate::{
        data::{
            builds::{
                BuildFactory,
                CHECKPOINT,
                CONFIG,
            },
            catalog::{
                architecture_names,
                resolve::ResolvedBuild,
            },
        },
        kits::images::support::card::{
            LABEL_NAMES,
            LABELS,
        },
    };

    /// What [`assert_timm_rows`] holds the rows' labels to.
    #[derive(Clone, Copy, Debug)]
    pub enum LabelRule<'a> {
        /// The rows by label set, `""` for the unlabelled ones (a headless
        /// trunk, a pretraining-only repo).
        Counts(&'a [(&'a str, usize)]),
        /// Only that a row with labels names them too; the kit checks the
        /// rest on the rows returned.
        Any,
    }

    /// Asserts that `factory` lists `n_rows` rows, each a timm hub repo of an
    /// architecture `C` has a class of (`timm/{arch}.{tag}`), its
    /// checkpoint pinned, with its `config.json`, and its labels (where it
    /// has them) with their names, the label sets as `labels` says.
    ///
    /// # Returns
    /// The rows, by name, for the kit's own further checks.
    ///
    /// # Panics
    /// When a row breaks any of that; the message names the row.
    #[track_caller]
    pub fn assert_timm_rows<C: ImageKitContract>(
        factory: &BuildFactory<ImageConstructConfig<C>>,
        n_rows: usize,
        labels: LabelRule<'_>,
    ) -> Vec<(String, ResolvedBuild)> {
        let rows = factory.list();
        assert_eq!(rows.len(), n_rows, "{}'s rows", C::KIT);
        let architectures = architecture_names(C::CATALOG_CONTRACT).unwrap();
        let mut by_labels: BTreeMap<String, usize> = BTreeMap::new();
        let mut named = Vec::new();
        for (_, row) in rows {
            let name = row.name.to_string();
            let map = row.resource_set();
            map.try_validate()
                .unwrap_or_else(|e| panic!("{name}: {e:#}"));
            let arch = name
                .strip_prefix("timm/")
                .and_then(|n| n.split_once('.'))
                .map(|(arch, _)| arch)
                .unwrap_or_else(|| panic!("{name}: a timm repo's name"));
            assert!(
                architectures.iter().any(|a| a == arch),
                "{name}: an architecture {} builds",
                C::KIT
            );
            assert!(
                map.get(CHECKPOINT)
                    .and_then(|c| c.sha256.as_ref())
                    .is_some(),
                "{name}: a pinned checkpoint"
            );
            assert!(map.get(CONFIG).is_some(), "{name}: a config.json");
            let label_set = map.get(LABELS).map(|l| l.name.to_string());
            assert_eq!(
                label_set.is_some(),
                map.get(LABEL_NAMES).is_some(),
                "{name}: labels and their names together"
            );
            *by_labels.entry(label_set.unwrap_or_default()).or_default() += 1;
            named.push((name, row));
        }
        if let LabelRule::Counts(counts) = labels {
            let want: BTreeMap<String, usize> =
                counts.iter().map(|(k, n)| (k.to_string(), *n)).collect();
            assert_eq!(by_labels, want, "{}'s rows by label set", C::KIT);
        }
        named
    }

    /// Asserts that `factory` serves `C`'s kit through the built-in catalog
    /// alone.
    ///
    /// # Panics
    /// When it doesn't.
    #[track_caller]
    pub fn assert_timm_defaults_register<C: ImageKitContract>(
        factory: &BuildFactory<ImageConstructConfig<C>>
    ) {
        assert_eq!(factory.kit(), C::KIT);
        let names: Vec<&str> = factory.providers().iter().map(|p| p.name()).collect();
        assert_eq!(names, ["catalog"], "{}'s providers", C::KIT);
    }
}
