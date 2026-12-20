//! `images probe`.

use bunsen::{
    data::catalog::catalog_architectures,
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
    },
    kits::images::{
        classification::pretrained::image_kit_factories,
        support::{
            labels::{
                IMAGENET_LABEL_NAMES,
                imagenet_label_set,
            },
            timm::interop::TimmModelConfigMirror,
        },
    },
};

use crate::support::{
    ProbeArgs,
    ProbeTarget,
};

/// Writes a catalog extension for a timm Hub repo's image classifier, to
/// load with `--catalog-ext-path`.
///
/// The repo's `config.json` names its timm architecture, and the build is of
/// the catalog's template class of that name (`resnet/resnet50`), whose
/// geometry it takes, with the repo's classes, pool and input size. A head
/// of an `ImageNet` label set's class count binds that set and its lemmas.
/// The build is named, pinned, bound and probed as `language probe` writes
/// one, and checked over the catalog before it is written.
#[derive(clap::Args, Debug)]
pub struct ImagesProbeCommand {
    #[clap(flatten)]
    pub args: ProbeArgs,
}

impl ImagesProbeCommand {
    pub fn run(&self) -> BunsenResult<()> {
        self.args.run("images probe", |probe| {
            let config: TimmModelConfigMirror = serde_json::from_slice(&probe.file("config.json")?)
                .or_category(BunsenErrorCategory::Malformed, "config.json")?;
            target_of(&config)
        })
    }
}

/// The build a timm repo's `config` makes: the class of its architecture,
/// among the image kits' contracts', and the `ImageNet` label set of its
/// head's class count, if there is one.
fn target_of(config: &TimmModelConfigMirror) -> BunsenResult<ProbeTarget> {
    let mut found = None;
    for kit in image_kit_factories()? {
        let contract = kit.catalog_contract();
        if let Some(class) = catalog_architectures(contract)?
            .into_iter()
            .find(|a| a.name == config.architecture)
        {
            found = Some((contract, class));
            break;
        }
    }
    let (contract, class) = found.ok_or_else(|| {
        BunsenError::unsupported(format!(
            "its config.json names the timm architecture `{}`, which no image kit has a class of",
            config.architecture
        ))
    })?;
    log::info!("{}: the class `{}`", config.architecture, class.class);
    let refs = match imagenet_label_set(config.num_classes) {
        Some(set) => vec![
            ("labels".to_string(), set.to_string()),
            ("label_names".to_string(), IMAGENET_LABEL_NAMES.to_string()),
        ],
        None => {
            log::warn!(
                "{} classes: no ImageNet label set has that many; the build has no labels",
                config.num_classes
            );
            Vec::new()
        }
    };
    Ok(ProbeTarget {
        contract: contract.to_string(),
        class: Some(class.class.to_string()),
        refs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A timm `config.json` of `architecture` with a head of `classes`.
    fn config(
        architecture: &str,
        classes: usize,
    ) -> TimmModelConfigMirror {
        serde_json::from_value(serde_json::json!({
            "architecture": architecture,
            "num_classes": classes,
            "num_features": 512,
            "pretrained_cfg": {
                "input_size": [3, 224, 224],
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
        }))
        .unwrap()
    }

    /// An architecture is its kit's class; an `ImageNet` head binds its
    /// label set and the lemmas, another head none; an architecture no kit
    /// has a class of is refused.
    #[test]
    fn test_target_of() {
        let target = target_of(&config("resnet50", 1000)).unwrap();
        assert_eq!(
            (target.contract.as_str(), target.class.as_deref()),
            ("resnet-classifier", Some("resnet/resnet50"))
        );
        assert_eq!(
            target.refs,
            [
                ("labels".to_string(), "/imagenet/synsets-1k".to_string()),
                ("label_names".to_string(), "/imagenet/lemmas".to_string()),
            ]
        );
        let target = target_of(&config("vit_base_patch16_224", 11821)).unwrap();
        assert_eq!(target.contract, "vit-classifier");
        assert_eq!(target.refs[0].1, "/imagenet/synsets-12k");
        assert!(target_of(&config("resnet18", 10)).unwrap().refs.is_empty());
        let err = target_of(&config("efficientnet_b0", 1000)).unwrap_err();
        assert!(err.to_string().contains("efficientnet_b0"), "{err}");
    }
}
