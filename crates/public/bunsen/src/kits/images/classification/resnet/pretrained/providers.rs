//! # `ResNet` pretrained providers

use alloc::sync::Arc;

use crate::data::builds::BuildProvider;

/// The `ResNet` kit's name: its rows' `kit` tag.
pub const RESNET_KIT: &str = "resnet";

/// The key of the checkpoint in a `ResNet` resource set.
pub use crate::data::builds::CHECKPOINT;

/// The `kind` label of every checkpoint here: a `PyTorch` state dict in
/// fp32.
pub const PYTORCH_FP32: &str = "pytorch fp32";

/// What the resnet kit's loader implements, as a build catalog's contract:
/// `contract.yml`, gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const RESNET_CONTRACT: &str = include_str!("contract.yml");

/// The contract the kit's loader implements, by its name in the built-in
/// catalog's `$contracts`: the kit's `catalog:` rows are its builds.
pub const RESNET_CATALOG_CONTRACT: &str = "resnet-classifier";

/// `ResNet`'s compiled-in providers, in search order: the catalog provider,
/// then `hf:org/repo`, a timm hub repo of a `ResNet` the kit builds
/// (`hf:timm/resnet50.a1_in1k`): its `model.safetensors` and its
/// `config.json`, whose architecture names the geometry.
pub fn default_resnet_providers() -> Vec<Arc<dyn BuildProvider>> {
    crate::kits::images::support::pretrained::timm_providers(RESNET_CATALOG_CONTRACT)
}

/// `ResNet`'s factory: [`default_resnet_providers`] behind
/// [`ResNetConstructConfig`](super::ResNetConstructConfig).
///
/// # Errors
/// As [`BuildFactory::register`](crate::data::builds::BuildFactory::register), if two of the defaults share a name,
/// which the tests pin they do not.
pub fn default_resnet_factory()
-> crate::errors::BunsenResult<crate::data::builds::BuildFactory<super::ResNetConstructConfig>> {
    crate::data::builds::BuildFactory::new().with_providers(default_resnet_providers())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::{
        data::builds::{
            BuildFactory,
            CONFIG,
            GEOMETRY,
        },
        errors::{
            LookupError,
            testing::ErrorMatcher,
        },
        kits::images::{
            classification::resnet::{
                ResNetContractConfig,
                pretrained::RESNET_KIT,
            },
            support::card::{
                LABEL_NAMES,
                LABELS,
            },
        },
    };

    /// Every row binds its head's `ImageNet` labels and pins its checkpoint.
    #[test]
    fn test_every_row_binds_labels_and_a_pinned_checkpoint() {
        let factory = super::super::default_resnet_factory().unwrap();
        for (_, row) in &factory.list() {
            let name = &row.name;
            let map = &row.resource_set();
            map.validate().unwrap();
            let labels = &map.get(LABELS).unwrap().name;
            // An `ImageNet`-12k pretraining is tagged `in12k`; its 1k
            // fine-tunes `in12k_ft_in1k`.
            if name.to_string().ends_with("in12k") {
                assert_eq!(labels, "imagenet/synsets-12k", "{name}");
            } else {
                assert_eq!(labels, "imagenet/synsets-1k", "{name}");
            }
            assert_eq!(
                map.get(LABEL_NAMES).unwrap().name,
                "imagenet/lemmas",
                "{name}"
            );
            let checkpoint = map.get(CHECKPOINT).unwrap();
            assert!(checkpoint.sha256.is_some(), "{name}: every row is pinned");
            match name.segments()[0].as_str() {
                "torchvision" | "timm" => {}
                other => panic!("{name}: a row in {other}"),
            }
        }
    }

    /// A torchvision row states the geometry of a architecture class and is one
    /// pinned `.pth` under torchvision's base, the digest's first eight hex
    /// digits the tag in its name.
    #[test]
    fn test_a_torchvision_row_is_a_tagged_architecture_pth() {
        let factory = super::super::default_resnet_factory().unwrap();
        for (_, row) in &factory.list() {
            let name = &row.name;
            if name.segments()[0] != "torchvision" {
                continue;
            }
            let map = &row.resource_set();
            let checkpoint = map.get(CHECKPOINT).unwrap();
            let geometry = &row
                .args
                .get(GEOMETRY)
                .expect("every torchvision row states its geometry")
                .value;
            assert!(
                crate::data::catalog::catalog_architectures(RESNET_CATALOG_CONTRACT)
                    .unwrap()
                    .iter()
                    .any(|a| a.geometry == *geometry),
                "{name}: a geometry no architecture class of the resnet kit has",
            );
            assert_eq!(map.keys(), [CHECKPOINT, LABEL_NAMES, LABELS], "{name}");
            assert_eq!(checkpoint.format.as_deref(), Some(PYTORCH_FP32));
            let tag = checkpoint
                .file
                .rsplit_once('-')
                .map(|(_, tail)| tail.split('.').next().unwrap_or(""))
                .unwrap_or("");
            assert_eq!(tag.len(), 8, "{}", checkpoint.file);
            assert!(
                checkpoint.sha256.as_deref().unwrap().starts_with(tag),
                "{}",
                checkpoint.file
            );
        }
    }

    /// A timm row is a timm hub repo of an architecture: its class states
    /// the architecture's geometry, and its `config.json` the weights'
    /// settings over it.
    #[test]
    fn test_a_timm_row_is_a_hub_repo_of_an_architecture() {
        let factory = super::super::default_resnet_factory().unwrap();
        for (_, row) in &factory.list() {
            let name = &row.name;
            if name.segments()[0] != "timm" {
                continue;
            }
            let map = &row.resource_set();
            let checkpoint = map.get(CHECKPOINT).unwrap();
            let repo = name.segments()[1].as_str();
            let architecture = repo.split_once('.').map(|(a, _)| a).unwrap_or(repo);
            assert_eq!(
                row.args.get(GEOMETRY).map(|a| &a.value),
                Some(
                    &serde_json::to_value(
                        crate::data::catalog::architecture_geometry::<ResNetContractConfig>(
                            "resnet-classifier",
                            &architecture
                        )
                        .unwrap()
                    )
                    .unwrap()
                ),
                "{name}: its class's geometry is {architecture}'s"
            );
            assert_eq!(
                map.keys(),
                [CHECKPOINT, CONFIG, LABEL_NAMES, LABELS],
                "{name}"
            );
            assert_eq!(checkpoint.file, "model.safetensors");
            assert_eq!(checkpoint.format.as_deref(), Some("safetensors"));
            assert_eq!(map.get(CONFIG).unwrap().file, "config.json");
        }
    }

    /// The kit has 5 torchvision rows, 140 timm rows and 76 architecture
    /// classes.
    #[test]
    fn test_the_row_counts() {
        let factory = super::super::default_resnet_factory().unwrap();
        let rows = factory.list();
        let in_namespace = |namespace: &str| {
            rows.iter()
                .filter(|(_, row)| row.name.segments()[0] == namespace)
                .count()
        };
        // The `resnet-classifier` builds of the built-in catalog,
        // `bunsen-catalog/catalog/resnet.yml` (from
        // `validation/catalog_builder/probe_contracts/resnet.yml`; its timm
        // rows by `cargo catalog timm-rows --kit resnet`).
        assert_eq!(
            (in_namespace("torchvision"), in_namespace("timm")),
            (5, 140)
        );
        // The architecture classes, generated from the kit's architecture
        // classes.
        assert_eq!(
            crate::data::catalog::architecture_names(RESNET_CATALOG_CONTRACT)
                .unwrap()
                .len(),
            76
        );
    }

    /// The factory answers full names and shorter spellings, torchvision's
    /// rows listed first; a legacy timm name is an alias of its hub repo; a
    /// bare name both namespaces have is ambiguous.
    #[test]
    fn test_the_factory_lists_its_refs() {
        let factory = super::super::default_resnet_factory().unwrap();
        let ids = factory.ids();
        // Every row of `test_the_row_counts`: 5 + 140.
        assert_eq!(ids.len(), 145);
        assert_eq!(ids[0], "catalog:torchvision/resnet18");
        assert_eq!(ids[5], "catalog:timm/resnet18.a1_in1k");

        let file = |spec: &str| {
            factory.lookup(spec).ok().map(|(_, row)| {
                (
                    row.name.to_string(),
                    row.resource_set().get(CHECKPOINT).unwrap().file.clone(),
                )
            })
        };
        let row = |name: &str, file: &str| Some((name.to_string(), file.to_string()));
        assert_eq!(
            file("resnet50"),
            row("torchvision/resnet50", "resnet50-0676ba61.pth")
        );
        // Both namespaces have a resnet34.
        ErrorMatcher::lookup()
            .message_contains("`resnet34` is ambiguous: ")
            .assert_err(&factory.lookup("resnet34"));
        assert_eq!(
            file("timm/resnet34"),
            row("timm/resnet34.bt_in1k", "model.safetensors")
        );
        assert_eq!(
            file("resnet18_a1"),
            row("timm/resnet18.a1_in1k", "model.safetensors")
        );
        assert_eq!(
            file("resnet50.a1_in1k"),
            row("timm/resnet50.a1_in1k", "model.safetensors")
        );
        assert_eq!(file("resnet50_a1"), None);
    }

    /// `contract.yml` loads as a base catalog's contracts, and its slots are
    /// the resource keys the loader reads, of the kinds it reads them as.
    #[test]
    fn test_the_contract_is_the_loaders() {
        use crate::{
            data::builds::CONFIG,
            kits::{
                images::support::card::{
                    EVAL_TRANSFORM,
                    LABEL_NAMES,
                    LABELS,
                },
                support::pretrained::catalog_contracts::testing::contract_lines,
            },
        };
        assert_eq!(
            contract_lines(RESNET_CONTRACT),
            [
                format!("resnet-classifier: {CHECKPOINT} [{PYTORCH_FP32}, safetensors]"),
                format!("resnet-classifier: {CONFIG}? [json]"),
                format!("resnet-classifier: {LABEL_NAMES}? [synset-lemmas]"),
                format!("resnet-classifier: {LABELS}? [synsets]"),
                format!("resnet-classifier: {EVAL_TRANSFORM}?: \"$object\""),
                "resnet-classifier: geometry?: \"geometry\"".to_string(),
            ]
        );
    }

    /// The default factory is the catalog provider, then `hf:`, serving the
    /// kit; a torchvision row states its architecture class's geometry, and a
    /// timm row takes it from its architecture's class.
    #[test]
    fn test_the_defaults_register() {
        let factory = default_resnet_factory().unwrap();
        assert_eq!(factory.kit(), RESNET_KIT);
        assert_eq!(factory.providers().len(), 2);
        assert_eq!(factory.ids().len(), 145);
        let (provider, row) = factory.lookup("resnet18_a1").unwrap();
        assert_eq!(provider, "catalog");
        // A legacy name is an alias of the hub repo with its weights.
        assert_eq!(row.name, "timm/resnet18.a1_in1k");
        // The rows that state resnet34's geometry.
        let resnet34 = serde_json::to_value(
            crate::data::catalog::architecture_geometry::<ResNetContractConfig>(
                "resnet-classifier",
                &"resnet34",
            )
            .unwrap(),
        )
        .unwrap();
        let for_34: Vec<String> = factory
            .list()
            .iter()
            .filter(|(_, row)| {
                row.args
                    .get(crate::data::builds::GEOMETRY)
                    .map(|a| &a.value)
                    == Some(&resnet34)
            })
            .map(|(p, row)| format!("{p}:{}", row.name))
            .collect();
        assert_eq!(for_34[0], "catalog:torchvision/resnet34");
        assert!(for_34.len() > 1);
        assert!(
            for_34[1..]
                .iter()
                .all(|r| r.starts_with("catalog:timm/resnet34.")),
            "{for_34:?}"
        );
        ErrorMatcher::illegal()
            .message_eq("duplicate provider \"catalog\"")
            .has_cause::<LookupError>()
            .assert_err(
                &BuildFactory::<super::super::ResNetConstructConfig>::new()
                    .with_providers(default_resnet_providers())
                    .unwrap()
                    .with_providers(default_resnet_providers()),
            );
    }
}
