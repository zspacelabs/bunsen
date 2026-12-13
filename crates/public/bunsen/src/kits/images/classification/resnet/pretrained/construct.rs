//! # Constructing a `ResNet` pretrained

use burn::tensor::Device;

use crate::{
    blocks::images::models::conv_net::ConvNetModel,
    data::resources::LoadedResourceSet,
    errors::BunsenResult,
    kits::images::{
        classification::resnet::{
            ResNetContractConfig,
            pretrained::RESNET_KIT,
        },
        support::{
            pretrained::{
                ImageConstructConfig,
                ImageKitContract,
            },
            timm::interop::TimmModelConfigMirror,
        },
    },
};

/// How a `ResNet` pretrained is built: the config the model is
/// initialised from before the checkpoint is read into it.
///
/// `ResNet`'s [`ConstructInit`](crate::data::builds::ConstructInit) hook, behind
/// [`default_resnet_factory`](super::default_resnet_factory). It
/// builds a [`ConvNetModel`] from the config, reads the checkpoint into it with
/// [`load_resnet`](crate::kits::images::classification::resnet::interop::torchvision::load_resnet),
/// and reads the build's [`ImageModelCard`](crate::kits::images::support::card::ImageModelCard): its eval transform and labels.
///
/// A `PyTorch` checkpoint does not describe its own geometry, so the config
/// comes from [`with_config`](Self::with_config), which wins and is what a
/// given path needs; else from the geometry the row states; else, for a timm
/// hub repo, from its `config.json`'s architecture
/// ([`resnet_contract_config`](crate::kits::images::classification::resnet::interop::timm::resnet_contract_config)). To build a modified model, resolve the name, set the
/// config on the deferred model's `hook`, then load it;
/// `examples/resnet_tiny` swaps the activation this way before the
/// weights land.
pub type ResNetConstructConfig = ImageConstructConfig<ResNetContractConfig>;

impl ImageKitContract for ResNetContractConfig {
    type Model = ConvNetModel;

    const CATALOG_CONTRACT: &'static str = super::RESNET_CATALOG_CONTRACT;
    const CONSTRUCT: &'static str = "ResNetConstructConfig";
    const KIT: &'static str = RESNET_KIT;

    fn num_classes(&self) -> Option<usize> {
        Some(self.num_classes)
    }

    fn from_timm_config(config: &TimmModelConfigMirror) -> BunsenResult<Self> {
        crate::kits::images::classification::resnet::interop::timm::resnet_contract_config(config)
    }

    fn with_timm_config(
        self,
        config: &TimmModelConfigMirror,
    ) -> BunsenResult<Self> {
        crate::kits::images::classification::resnet::interop::timm::with_resnet_timm_config(
            self, config,
        )
    }

    fn load(
        loaded: &LoadedResourceSet,
        config: &Self,
        device: &Device,
        policy: crate::data::formats::LoadPolicy,
    ) -> BunsenResult<ConvNetModel> {
        crate::kits::images::classification::resnet::interop::torchvision::load_resnet(
            loaded, config, device, policy,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::{
            Path,
            PathBuf,
        },
    };

    use super::*;
    use crate::{
        data::{
            builds::{
                BuildRef,
                ConstructInit,
                DeferredBuild,
                GEOMETRY,
            },
            cache::BunsenDiskCacheOptions,
            formats::LoadPolicy,
            resources::{
                ResourceCache,
                ResourceCacheOptions,
                ResourceSet,
            },
        },
        errors::{
            BunsenErrorKind,
            ConstraintError,
            LookupError,
            Rule,
            testing::{
                ErrorMatcher,
                predicate,
                value,
            },
        },
        kits::images::{
            classification::resnet::{
                ResNetContractConfig,
                pretrained::{
                    CHECKPOINT,
                    default_resnet_factory,
                },
            },
            support::{
                card::{
                    EVAL_TRANSFORM,
                    LABEL_NAMES,
                    LABELS,
                },
                transform::{
                    ImageEvalTransformConfig,
                    ImageInterpolation,
                },
            },
        },
        support::testing::{
            assert_config_eq,
            cpu_device,
        },
    };

    /// An offline cache under `dir`.
    fn offline_cache(dir: &Path) -> ResourceCache {
        ResourceCache::new(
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

    /// The hook and the deferred model of the `resnet50` row.
    fn resnet50_row(cache: &ResourceCache) -> (ResNetConstructConfig, BuildRef) {
        let named = default_resnet_factory()
            .unwrap()
            .resolve("resnet50", cache)
            .unwrap();
        (named.config.clone(), named.model)
    }

    /// A file under `dir` that is not a state dict.
    fn junk_checkpoint(dir: &Path) -> PathBuf {
        let file = dir.join("ckpt.pth");
        fs::write(&file, b"not a state dict").unwrap();
        file
    }

    /// A refusal, of one of `kinds`, for a missing `with_config` config.
    fn missing_config(kinds: &[BunsenErrorKind]) -> ErrorMatcher {
        ErrorMatcher::new()
            .with_kind_matching(value::one_of(kinds.to_vec()))
            .cause(predicate("a missing config", |e: &ConstraintError| {
                e.field == "config" && e.rule == Rule::Missing
            }))
            .frame_contains("with_config")
    }

    /// A torchvision row states its eval transform (bilinear, a 0.875 crop:
    /// timm's `tv_in1k` configs) and binds `ImageNet`-1k's labels.
    #[test]
    fn test_a_torchvision_row_states_its_card() {
        let dir = tempfile::tempdir().unwrap();
        let cache = offline_cache(dir.path());
        let named = default_resnet_factory()
            .unwrap()
            .resolve("torchvision/resnet18", &cache)
            .unwrap()
            .model;
        let transform: ImageEvalTransformConfig = named.stated(EVAL_TRANSFORM).unwrap().unwrap();
        assert_eq!(
            transform,
            ImageEvalTransformConfig::new()
                .with_interpolation(ImageInterpolation::Bilinear)
                .with_crop_pct(0.875)
        );
        let set = named.to_resource_set();
        assert_eq!(set.get(LABELS).unwrap().file, "imagenet_synsets.txt");
        assert_eq!(
            set.get(LABEL_NAMES).unwrap().file,
            "imagenet_synset_to_lemma.txt"
        );
    }

    /// The hook builds a row from the architecture class the row names.
    #[test]
    fn test_the_hook_takes_the_geometry_a_row_names() {
        let dir = tempfile::tempdir().unwrap();
        let (hook, named) = resnet50_row(&offline_cache(dir.path()));
        assert_config_eq(
            "resnet50",
            &hook.config_for(&named, None).unwrap(),
            &crate::data::catalog::architecture_geometry::<ResNetContractConfig>(
                "resnet-classifier",
                &"resnet50",
            )
            .unwrap(),
        );
    }

    /// An explicit config wins over a row's architecture class, and builds a
    /// given checkpoint.
    #[test]
    fn test_an_explicit_config_wins() {
        let dir = tempfile::tempdir().unwrap();
        let (hook, named) = resnet50_row(&offline_cache(dir.path()));
        let resnet18 = crate::data::catalog::architecture_geometry::<ResNetContractConfig>(
            "resnet-classifier",
            &"resnet18",
        )
        .unwrap();
        let explicit = hook.with_config(resnet18.clone());
        assert_config_eq(
            "an explicit config wins over the class's geometry",
            &explicit.config_for(&named, None).unwrap(),
            &resnet18,
        );
        let given = BuildRef::from(ResourceSet::given(
            "mine",
            CHECKPOINT,
            junk_checkpoint(dir.path()),
        ));
        assert_config_eq(
            "resnet18",
            &explicit.config_for(&given, None).unwrap(),
            &resnet18,
        );
    }

    /// A checkpoint path is not a name the factory knows: resolving it is a
    /// `Lookup` refusal.
    #[test]
    fn test_a_path_is_not_a_factory_name() {
        let dir = tempfile::tempdir().unwrap();
        let file = junk_checkpoint(dir.path());
        let spec = file.to_str().unwrap();
        ErrorMatcher::lookup()
            .message_contains(&format!("no pretrained {spec:?}"))
            .has_cause::<LookupError>()
            .assert_err(
                &default_resnet_factory()
                    .unwrap()
                    .resolve(spec, &offline_cache(dir.path())),
            );
    }

    /// A given checkpoint with neither a architecture class nor an explicit
    /// config is refused, by the hook and through the loading pathway, before
    /// its bytes are read.
    #[test]
    fn test_a_given_checkpoint_needs_a_config() {
        let dir = tempfile::tempdir().unwrap();
        let cache = offline_cache(dir.path());
        let (hook, _) = resnet50_row(&cache);
        let file = junk_checkpoint(dir.path());
        let given = BuildRef::from(ResourceSet::given("mine", CHECKPOINT, &file));
        missing_config(&[BunsenErrorKind::Illegal]).assert_err(&hook.config_for(&given, None));

        // Through the pathway: the refusal comes before the file is read.
        let err = DeferredBuild::<ResNetConstructConfig>::from_resource_set(ResourceSet::given(
            "mine", CHECKPOINT, &file,
        ))
        .unwrap()
        .load(
            &offline_cache(dir.path()),
            &cpu_device(),
            LoadPolicy::load_as_stored(),
        );
        // The loading pathway is an input boundary, which may re-mark the
        // hook's `Illegal` as `Policy`.
        missing_config(&[BunsenErrorKind::Policy]).assert_err(&err);
    }

    /// A stated geometry that doesn't read as a config is an error, which a
    /// timm `config.json` never replaces.
    #[test]
    fn test_a_stated_geometry_must_read_as_a_config() {
        let dir = tempfile::tempdir().unwrap();
        let (hook, mut bad) = resnet50_row(&offline_cache(dir.path()));
        if let BuildRef::Named { build, .. } = &mut bad {
            build
                .args
                .get_mut(GEOMETRY)
                .expect("a stated geometry")
                .value = serde_json::json!({"layers": "not a list"});
        }
        ErrorMatcher::illegal()
            .message_contains("doesn't read as its config")
            .assert_err(&hook.config_for(&bad, None));
    }

    /// The construct hook is `ResNet`'s kit's.
    #[test]
    fn test_the_hook_is_the_resnet_kits() {
        assert_eq!(<ResNetConstructConfig as ConstructInit>::KIT, RESNET_KIT);
    }
}
