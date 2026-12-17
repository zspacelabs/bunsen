//! Deferred builds: a resolved ref and its hook, not yet loaded.

use alloc::{
    collections::BTreeMap,
    format,
    string::String,
    sync::Arc,
};
use std::path::PathBuf;

use burn::tensor::{
    DType,
    Device,
    FloatDType,
};

use crate::{
    burner::device::max_buffer_bytes,
    data::{
        builds::{
            BuildRef,
            ConstructInit,
            Loaded,
        },
        resources::{
            CacheStatus,
            ConvertedWeights,
            LoadedResourceSet,
            ResourceCache,
            ResourceSet,
        },
    },
    errors::{
        BunsenBlame,
        BunsenResult,
        ResultContext,
    },
};

/// A model not yet loaded: its resource set, and the hook that will build
/// it.
///
/// What a name resolved to. [`BuildFactory::resolve`] hands one back
/// from a spec; a resource set from elsewhere, a checkpoint on disk say,
/// becomes one through [`from_resource_set`](Self::from_resource_set),
/// and any [`BuildRef`] through [`try_new`](Self::try_new). Either way the hook is
/// [`ConstructInit::for_resource_set`]'s choice, made from what the resource
/// set says about its resources (their `format`s): different providers' rows
/// may be read by different mechanisms, and the hook attached is the one for
/// this resource set.
///
/// Before loading, a caller may lay its own resources over the model's
/// ([`try_with_overlay`](Self::try_with_overlay)), ask where each resource stands
/// ([`status`](Self::status)), or adjust the public `hook`. Loading needs
/// nothing more: [`load`](Self::load) runs the hook's plan, the
/// [`ResourceCache`]'s load, and the hook's construct, and returns a
/// [`Loaded`] handle.
///
/// [`BuildFactory::resolve`]: super::BuildFactory::resolve
#[derive(Clone, Debug)]
pub struct DeferredBuild<H: ConstructInit> {
    /// What resolved: a row of a provider, or a given resource set.
    pub model: BuildRef,

    /// The kit's hook for it, chosen by the resource set. Public, so that a
    /// caller doing surgery of its own, a config the model is built from say,
    /// can adjust what it was given; it never has to build one.
    pub config: H,
}

impl<H: ConstructInit> DeferredBuild<H> {
    /// `model` with the hook its resource set calls for.
    ///
    /// # Errors
    /// As [`ConstructInit::for_resource_set`]: a resource of a kind the kit
    /// cannot read.
    pub fn try_new(model: BuildRef) -> BunsenResult<Self> {
        let config = H::for_resource_set(&model.to_resource_set())?;
        Ok(Self { model, config })
    }

    /// A resource set from elsewhere, a checkpoint on disk say, as a
    /// deferred model.
    ///
    /// # Errors
    /// As [`try_new`](Self::try_new).
    pub fn from_resource_set(map: ResourceSet) -> BunsenResult<Self> {
        Self::try_new(BuildRef::from(map))
    }

    /// The qualified id, or the given resource set's name.
    pub fn id(&self) -> String {
        self.model.id()
    }

    /// The resource set as it stands.
    pub fn to_resource_set(&self) -> ResourceSet {
        self.model.to_resource_set()
    }

    /// The caller's resources over the model's, by key: a `--vocab` over a
    /// row. The hook stays; it was chosen for the model's own resources.
    ///
    /// # Errors
    /// As [`BuildRef::try_with_overlay`].
    pub fn try_with_overlay(
        self,
        map: ResourceSet,
    ) -> BunsenResult<Self> {
        Ok(Self {
            model: self.model.try_with_overlay(map)?,
            config: self.config,
        })
    }

    /// Where every resource stands, by key, without touching bytes.
    pub fn status(
        &self,
        cache: &ResourceCache,
    ) -> BTreeMap<String, CacheStatus> {
        cache.map_status(&self.to_resource_set())
    }

    /// The hook's plan: the resource set completed, before anything but what
    /// the plan itself looks at is fetched.
    ///
    /// # Errors
    /// As [`ConstructInit::plan`], under a frame naming the kit and the model.
    /// The model is the caller's input: an error it causes blamed on the
    /// caller has its blame passed to the
    /// [`User`](crate::errors::BunsenBlame::User)
    /// ([`blame_passed`](crate::errors::BunsenError::blame_passed)); bunsen's
    /// own bugs keep theirs.
    pub fn plan(
        &self,
        cache: &ResourceCache,
    ) -> BunsenResult<ResourceSet> {
        self.config
            .plan(&self.model, cache)
            .with_context(|| format!("planning {} {:?}", H::KIT, self.id()))
            .blame_passed(BunsenBlame::User)
    }

    /// Loads: [`ConstructInit::plan`], [`ResourceCache::load`],
    /// [`ConstructInit::try_init`] under `policy`. The whole pathway once a
    /// model is in hand, whether it came from a factory, a path, or a
    /// manifest.
    ///
    /// # Errors
    /// As [`ConstructInit::plan`], [`ResourceCache::load`] and
    /// [`ConstructInit::try_init`], under a frame naming the kit and the
    /// model. The model and its files are the caller's input: an error they
    /// cause blamed on the caller has its blame passed to the
    /// [`User`](crate::errors::BunsenBlame::User)
    /// ([`blame_passed`](crate::errors::BunsenError::blame_passed)); bunsen's
    /// own bugs keep theirs.
    pub fn load(
        &self,
        cache: &ResourceCache,
        device: &Device,
        policy: crate::data::formats::LoadPolicy,
    ) -> BunsenResult<Loaded<H::Construct>> {
        let load = || -> BunsenResult<Loaded<H::Construct>> {
            let planned = self.config.plan(&self.model, cache)?;
            let converted = self.converted(cache, &planned, device, policy);
            let (resources, handle) = match &converted {
                Some(copy @ Converted { weights, path, .. }) if path.is_file() => {
                    let rest = without(&planned, weights);
                    let resources = cache.load(&rest)?;
                    match self.config.try_init_converted(
                        &self.model,
                        &resources,
                        path,
                        device,
                        policy,
                    ) {
                        Ok(handle) => {
                            copy.ensure_manifest::<H>();
                            crate::data::resources::mark_converted_used(path);
                            log::info!("{}: weights from {}", H::KIT, path.display());
                            (resources, handle)
                        }
                        Err(e) => {
                            log::warn!(
                                "{}: the converted weights at {} did not load ({e}); loading the \
                                 weights' files",
                                H::KIT,
                                path.display()
                            );
                            self.load_and_convert(
                                cache,
                                &planned,
                                device,
                                policy,
                                converted.as_ref(),
                            )?
                        }
                    }
                }
                _ => self.load_and_convert(cache, &planned, device, policy, converted.as_ref())?,
            };
            let summary = self
                .model
                .summary()
                .with_applied(H::applied_presets(&handle));
            Ok(Loaded {
                name: resources.map.name.clone(),
                handle,
                resources,
                summary,
            })
        };
        load()
            .with_context(|| format!("loading {} {:?}", H::KIT, self.id()))
            .blame_passed(BunsenBlame::User)
    }
}

impl<H: ConstructInit> DeferredBuild<H> {
    /// The weights a converted copy would stand in for, and where the copy
    /// is or would be, when the cache keeps converted weights, the kit keeps
    /// a copy, and the weights are pinned; `None` otherwise.
    fn converted(
        &self,
        cache: &ResourceCache,
        planned: &ResourceSet,
        device: &Device,
        policy: crate::data::formats::LoadPolicy,
    ) -> Option<Converted> {
        if !cache.converted_weights().keeps() {
            return None;
        }
        let weights = self.config.converted_weights(planned)?;
        let facets = converted_facets(policy, device);
        let key = cache.converted_key(H::KIT, &weights, &facets)?;
        let path = cache.converted_path(H::KIT, &weights, &key)?;
        Some(Converted {
            weights,
            path,
            key,
            facets,
        })
    }

    /// `planned` loaded and built the whole way, and, given a `converted`
    /// path, the weights as built written there for the next load: to a
    /// `.partial` beside it first, then renamed, so a copy is never half
    /// there. A copy that cannot be written is logged, not an error.
    fn load_and_convert(
        &self,
        cache: &ResourceCache,
        planned: &ResourceSet,
        device: &Device,
        policy: crate::data::formats::LoadPolicy,
        converted: Option<&Converted>,
    ) -> BunsenResult<(LoadedResourceSet, Arc<H::Construct>)> {
        let resources = cache.load(planned)?;
        let handle = self
            .config
            .try_init(&self.model, &resources, device, policy)?;
        if let Some(Converted {
            weights,
            path,
            key,
            facets,
        }) = converted
        {
            let partial = path.with_extension("bpk.partial");
            let written = path
                .parent()
                .map_or(Ok(()), std::fs::create_dir_all)
                .map_err(crate::errors::sys_at("create", path))
                .and_then(|()| self.config.save_converted(&handle, &partial))
                .and_then(|()| {
                    std::fs::rename(&partial, path)
                        .map_err(crate::errors::sys_at("rename", &partial))
                })
                .and_then(|()| {
                    crate::data::resources::ConvertedManifest::new(H::KIT, key, facets, weights)
                        .write(path)
                });
            match written {
                Ok(()) => {
                    log::info!("{}: converted weights saved to {}", H::KIT, path.display());
                    if cache.converted_weights() == ConvertedWeights::KeepAndDropDownloads {
                        drop_downloads::<H>(cache, &resources, weights);
                    }
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&partial);
                    log::warn!("{}: converted weights not saved ({e})", H::KIT);
                }
            }
        }
        Ok((resources, handle))
    }
}

/// Under [`ConvertedWeights::KeepAndDropDownloads`], once a copy is saved:
/// removes the weights' files this load downloaded, which the copy stands
/// for. A file the cache already held, or one from a local directory, stays;
/// a removal that fails is logged, not an error. The load's `resources` keep
/// the removed paths.
fn drop_downloads<H: ConstructInit>(
    cache: &ResourceCache,
    resources: &LoadedResourceSet,
    weights: &ResourceSet,
) {
    use crate::data::resources::Provenance;
    let downloaded: Vec<&std::path::Path> = weights
        .resources
        .keys()
        .filter_map(|key| resources.get(key))
        .filter(|part| part.provenance == Provenance::Downloaded)
        .map(|part| part.path.as_path())
        .collect();
    if downloaded.is_empty() {
        return;
    }
    match cache.remove_cached_paths(&downloaded) {
        Ok(freed) => log::info!(
            "{}: dropped {} downloaded weight files ({freed} bytes), which the converted copy \
             stands for",
            H::KIT,
            downloaded.len()
        ),
        Err(e) => log::warn!("{}: downloaded weights not dropped ({e})", H::KIT),
    }
}

/// A kit's converted copy of a load's weights: the weights it stands for,
/// where it is or would be, its key, and the load's choices the key spells.
struct Converted {
    weights: ResourceSet,
    path: PathBuf,
    key: String,
    facets: String,
}

impl Converted {
    /// Writes the copy's manifest when it has none (one that could not be
    /// written with the copy), so `cache gc` does not take the copy for
    /// another version's. A failure is logged, not an error.
    fn ensure_manifest<H: ConstructInit>(&self) {
        use crate::data::resources::ConvertedManifest;
        if matches!(ConvertedManifest::read(&self.path), Ok(Some(_))) {
            return;
        }
        if let Err(e) =
            ConvertedManifest::new(H::KIT, &self.key, &self.facets, &self.weights).write(&self.path)
        {
            log::warn!("{}: converted weights' manifest not written ({e})", H::KIT);
        }
    }
}

/// `planned` without `weights`' resources.
fn without(
    planned: &ResourceSet,
    weights: &ResourceSet,
) -> ResourceSet {
    let mut rest = planned.clone();
    rest.resources
        .retain(|key, _| !weights.resources.contains_key(key));
    rest
}

/// The choices of a load a converted copy's key spells, beside its weights:
/// the load policy; the float dtypes the device supports, which the copy's
/// dtypes follow; and the largest buffer the device allocates, which decides
/// what is stored in chunks ([`TokenTable`]).
///
/// [`TokenTable`]: crate::blocks::transformers::embedding::TokenTable
fn converted_facets(
    policy: crate::data::formats::LoadPolicy,
    device: &Device,
) -> String {
    let floats = [
        FloatDType::F16,
        FloatDType::BF16,
        FloatDType::F32,
        FloatDType::F64,
    ]
    .map(|d| (d, device.supports_dtype(DType::from(d))));
    let max_buffer = max_buffer_bytes(device);
    format!("policy {policy:?}\ndevice floats {floats:?}\nmax buffer bytes {max_buffer:?}")
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::{
        data::{
            builds::testing::CheckpointPath,
            cache::BunsenDiskCacheOptions,
            catalog::{
                CatalogName,
                ResolvedBuild,
                document::{
                    ResourceEntry,
                    ResourceSource,
                },
            },
            resources::{
                Provenance,
                ResourceCacheOptions,
            },
        },
        errors::testing::ErrorMatcher,
        support::testing::cpu_device,
    };

    fn offline_cache(dir: &std::path::Path) -> ResourceCache {
        ResourceCache::try_new(
            ResourceCacheOptions::default()
                .with_disk(
                    BunsenDiskCacheOptions::default()
                        .with_cache_dir(Some(dir.join("cache")))
                        .without_transfer_observers(),
                )
                .with_offline(true),
        )
        .unwrap()
    }

    /// `catalog:a/small`, a build whose one resource is only remote.
    fn named() -> BuildRef {
        let n = |name: &str| CatalogName::parse(name).unwrap();
        let build = ResolvedBuild::new(n("a/small"), "small weights").with_resource(
            "checkpoint",
            n("a/small/checkpoint"),
            ResourceEntry::new(
                "small.pt",
                "pytorch",
                vec![ResourceSource::Url(
                    "https://a.example/small.pt".to_string(),
                )],
            ),
        );
        BuildRef::named("catalog", build, Default::default())
    }

    /// A given path is local already and loads in place through the hook
    /// its resource set called for; a name goes through the cache, which is
    /// offline here and has nothing local.
    #[test]
    fn test_status_and_load() {
        let dir = tempfile::tempdir().unwrap();
        let cache = offline_cache(dir.path());
        let file = dir.path().join("ckpt.pt");
        fs::write(&file, b"x").unwrap();
        let spec = file.to_str().unwrap();

        let given = DeferredBuild::<CheckpointPath>::from_resource_set(ResourceSet::given(
            spec,
            "checkpoint",
            &file,
        ))
        .unwrap();
        assert_eq!(given.id(), spec);
        assert_eq!(given.status(&cache)["checkpoint"], CacheStatus::LocalDir);
        assert_eq!(given.plan(&cache).unwrap(), given.to_resource_set());
        let loaded = given
            .load(
                &cache,
                &cpu_device(),
                crate::data::formats::LoadPolicy::load_as_stored(),
            )
            .unwrap();
        assert_eq!(*loaded.handle, file);
        assert_eq!(loaded.name, spec);
        assert_eq!(
            loaded.resources.get("checkpoint").unwrap().provenance,
            Provenance::LocalDir
        );
        assert!(format!("{given:?}").contains("CheckpointPath"));

        let named = DeferredBuild::<CheckpointPath>::try_new(named()).unwrap();
        assert_eq!(named.id(), "catalog:a/small");
        assert_eq!(named.status(&cache)["checkpoint"], CacheStatus::Remote);
        ErrorMatcher::refused()
            .frame_contains("loading kit \"catalog:a/small\"")
            .message_contains("the cache is offline")
            .assert_err(&named.load(
                &cache,
                &cpu_device(),
                crate::data::formats::LoadPolicy::load_as_stored(),
            ));
    }

    /// A hook that keeps converted weights: its construct is the
    /// checkpoint's text, marked by where it was read from; its copy, the
    /// text as a file.
    #[derive(Clone, Debug, Default)]
    struct Converting;

    impl ConstructInit for Converting {
        type Construct = String;

        const KIT: &'static str = "toy";

        fn for_resource_set(_map: &ResourceSet) -> BunsenResult<Self> {
            Ok(Self)
        }

        fn try_init(
            &self,
            _model: &BuildRef,
            loaded: &LoadedResourceSet,
            _device: &Device,
            _policy: crate::data::formats::LoadPolicy,
        ) -> BunsenResult<Arc<String>> {
            let text = fs::read_to_string(loaded.try_path("checkpoint")?).unwrap();
            Ok(Arc::new(format!("files: {text}")))
        }

        fn converted_weights(
            &self,
            map: &ResourceSet,
        ) -> Option<ResourceSet> {
            Some(map.family("checkpoint"))
        }

        fn try_init_converted(
            &self,
            _model: &BuildRef,
            loaded: &LoadedResourceSet,
            path: &std::path::Path,
            _device: &Device,
            _policy: crate::data::formats::LoadPolicy,
        ) -> BunsenResult<Arc<String>> {
            assert!(
                loaded.get("checkpoint").is_none(),
                "the weights' files are not loaded"
            );
            let text = fs::read_to_string(path).unwrap();
            Ok(Arc::new(format!("converted: {text}")))
        }

        fn save_converted(
            &self,
            construct: &String,
            path: &std::path::Path,
        ) -> BunsenResult<()> {
            let text = construct.strip_prefix("files: ").unwrap();
            fs::write(path, text).unwrap();
            Ok(())
        }
    }

    /// `catalog:a/pinned`: one pinned, remote-only resource holding `text`,
    /// with its file in `cache` already.
    fn pinned_in(
        cache: &ResourceCache,
        text: &str,
    ) -> BuildRef {
        use sha2::Digest;
        let pin: String = sha2::Sha256::digest(text.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let n = |name: &str| CatalogName::parse(name).unwrap();
        let mut entry = ResourceEntry::new(
            "w.bin",
            "toy",
            vec![ResourceSource::Url("https://a.example/w.bin".to_string())],
        );
        entry.sha256 = Some(pin);
        let build = ResolvedBuild::new(n("a/pinned"), "pinned weights").with_resource(
            "checkpoint",
            n("a/pinned/checkpoint"),
            entry,
        );
        let model = BuildRef::named("catalog", build, Default::default());
        let resource = model.to_resource_set().get("checkpoint").unwrap().clone();
        let path = cache.resource_path(&resource).unwrap();
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, text).unwrap();
        model
    }

    /// A first load reads the weights' files and saves the kit's copy; the
    /// next reads the copy; with the files cleared, an offline load still
    /// builds, from the copy. Off, the cache keeps no copy.
    #[test]
    fn test_converted_weights() {
        let dir = tempfile::tempdir().unwrap();
        let policy = crate::data::formats::LoadPolicy::load_as_stored();
        let device = cpu_device();
        let off = offline_cache(dir.path());
        let on = ResourceCache::try_new(
            ResourceCacheOptions::default()
                .with_disk(
                    BunsenDiskCacheOptions::default()
                        .with_cache_dir(Some(dir.path().join("cache")))
                        .without_transfer_observers(),
                )
                .with_offline(true)
                .with_converted_weights(crate::data::resources::ConvertedWeights::Keep),
        )
        .unwrap();
        let model = DeferredBuild::<Converting>::try_new(pinned_in(&on, "w1")).unwrap();

        let load = |cache: &ResourceCache| {
            model
                .load(cache, &device, policy)
                .map(|l| (*l.handle).clone())
        };
        assert_eq!(load(&off).unwrap(), "files: w1");
        let listed = |cache: &ResourceCache| {
            cache
                .cached_files(&"a/pinned".parse().unwrap())
                .unwrap()
                .into_iter()
                .map(|f| f.name)
                .collect::<Vec<_>>()
        };
        assert_eq!(listed(&on), ["a/pinned/checkpoint"], "off keeps no copy");

        assert_eq!(load(&on).unwrap(), "files: w1");
        assert_eq!(
            listed(&on),
            [
                "a/pinned/checkpoint",
                "a/pinned/converted",
                "a/pinned/converted"
            ]
        );
        // The copy and its manifest, which names the checkpoint it shadows.
        let copy = on
            .cached_files(&"a/pinned/converted".parse().unwrap())
            .unwrap()
            .into_iter()
            .find(|f| f.file.ends_with(".bpk"))
            .unwrap();
        let manifest = crate::data::resources::ConvertedManifest::read(&copy.path)
            .unwrap()
            .unwrap();
        assert_eq!(manifest.key, copy.pin);
        assert!(manifest.is_current());
        assert_eq!(
            manifest
                .shadows
                .iter()
                .map(|s| s.name.as_str())
                .collect::<Vec<_>>(),
            ["a/pinned/checkpoint"]
        );
        assert_eq!(load(&on).unwrap(), "converted: w1");
        // A hit on a copy without its manifest writes it.
        let manifest_path = crate::data::resources::converted_manifest_path(&copy.path);
        fs::remove_file(&manifest_path).unwrap();
        assert_eq!(load(&on).unwrap(), "converted: w1");
        assert_eq!(
            crate::data::resources::ConvertedManifest::read(&copy.path)
                .unwrap()
                .as_ref(),
            Some(&manifest)
        );

        let sources = on
            .cached_files(&"a/pinned/checkpoint".parse().unwrap())
            .unwrap();
        on.remove_cached(&sources).unwrap();
        assert_eq!(listed(&on), ["a/pinned/converted", "a/pinned/converted"]);
        assert_eq!(
            load(&on).unwrap(),
            "converted: w1",
            "no fetch: the cache is offline"
        );
        ErrorMatcher::refused()
            .message_contains("the cache is offline")
            .assert_err(&load(&off));
    }

    /// An overlay replaces by key and keeps the hook the model was given.
    #[test]
    fn test_with_overlay_keeps_the_hook() {
        let dir = tempfile::tempdir().unwrap();
        let cache = offline_cache(dir.path());
        let other = dir.path().join("other.pt");
        fs::write(&other, b"y").unwrap();

        let model = DeferredBuild::<CheckpointPath>::try_new(named())
            .unwrap()
            .try_with_overlay(ResourceSet::given("mine", "checkpoint", &other))
            .unwrap();
        assert_eq!(model.id(), "catalog:a/small");
        assert_eq!(
            model.to_resource_set().get("checkpoint").unwrap().file,
            "other.pt"
        );
        let loaded = model
            .load(
                &cache,
                &cpu_device(),
                crate::data::formats::LoadPolicy::load_as_stored(),
            )
            .unwrap();
        assert_eq!(*loaded.handle, other);
        assert_eq!(loaded.name, "catalog:a/small");
    }

    /// Under `KeepAndDropDownloads`, a load that downloaded the weights removes
    /// them once it saved their copy, which later loads read; weights the cache
    /// already held stay.
    #[cfg(feature = "fetch")]
    #[test]
    fn test_converted_weights_drop_downloads() {
        use crate::data::{
            cache::testing::serve_once,
            resources::ConvertedWeights,
        };
        let dir = tempfile::tempdir().unwrap();
        let policy = crate::data::formats::LoadPolicy::load_as_stored();
        let device = cpu_device();
        let cache = |offline: bool| {
            ResourceCache::try_new(
                ResourceCacheOptions::default()
                    .with_disk(
                        BunsenDiskCacheOptions::default()
                            .with_cache_dir(Some(dir.path().join("cache")))
                            .without_transfer_observers(),
                    )
                    .with_offline(offline)
                    .with_converted_weights(ConvertedWeights::KeepAndDropDownloads),
            )
            .unwrap()
        };
        let listed = |cache: &ResourceCache, build: &str| {
            cache
                .cached_files(&build.parse().unwrap())
                .unwrap()
                .into_iter()
                .map(|f| f.name)
                .collect::<Vec<_>>()
        };

        let live = serve_once("w.bin", b"w2");
        let served =
            DeferredBuild::<Converting>::try_new(served_build("a/served", &live, "w2")).unwrap();
        let online = cache(false);
        let load = |model: &DeferredBuild<Converting>, cache: &ResourceCache| {
            model
                .load(cache, &device, policy)
                .map(|l| (*l.handle).clone())
        };
        assert_eq!(load(&served, &online).unwrap(), "files: w2");
        assert_eq!(
            listed(&online, "a/served"),
            ["a/served/converted", "a/served/converted"],
            "the downloaded checkpoint is dropped; the copy and its manifest stay"
        );
        assert_eq!(load(&served, &cache(true)).unwrap(), "converted: w2");

        let held = DeferredBuild::<Converting>::try_new(pinned_in(&online, "w1")).unwrap();
        assert_eq!(load(&held, &online).unwrap(), "files: w1");
        assert_eq!(
            listed(&online, "a/pinned"),
            [
                "a/pinned/checkpoint",
                "a/pinned/converted",
                "a/pinned/converted"
            ],
            "a checkpoint the cache held stays"
        );
    }

    /// `catalog:{name}`: one resource at `url` holding `text`, pinned to it.
    #[cfg(feature = "fetch")]
    fn served_build(
        name: &str,
        url: &str,
        text: &str,
    ) -> BuildRef {
        use sha2::Digest;
        let pin: String = sha2::Sha256::digest(text.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let n = |name: &str| CatalogName::parse(name).unwrap();
        let mut entry =
            ResourceEntry::new("w.bin", "toy", vec![ResourceSource::Url(url.to_string())]);
        entry.sha256 = Some(pin);
        let build = ResolvedBuild::new(n(name), "served weights").with_resource(
            "checkpoint",
            n(&format!("{name}/checkpoint")),
            entry,
        );
        BuildRef::named("catalog", build, Default::default())
    }
    /// A converted copy's key spells the device's largest buffer: none on
    /// the CPU, wgpu's on a wgpu device, so a copy chunked for one is not
    /// read on the other.
    #[test]
    fn test_converted_facets_spell_the_buffer_limit() {
        let policy = crate::data::formats::LoadPolicy::load_as_stored();
        let cpu = converted_facets(policy, &cpu_device());
        assert!(cpu.starts_with("policy "), "{cpu}");
        assert!(cpu.ends_with("\nmax buffer bytes None"), "{cpu}");
        #[cfg(all(feature = "wgpu", not(feature = "cuda")))]
        if std::env::var_os("BURN_DEVICE").is_none() {
            let wgpu = converted_facets(policy, &crate::support::testing::performance_device());
            assert!(
                wgpu.ends_with("\nmax buffer bytes Some(2147483644)"),
                "{wgpu}"
            );
        }
    }
}
