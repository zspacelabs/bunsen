//! The image classification kits' table.

use alloc::{
    boxed::Box,
    sync::Arc,
    vec,
    vec::Vec,
};

use burn::tensor::Device;

use crate::{
    data::{
        builds::{
            BuildFactory,
            KitFactory,
            kit_named,
        },
        formats::LoadPolicy,
        pretrained::Prefabs,
        resources::ResourceCache,
    },
    errors::BunsenResult,
    kits::images::{
        classification::{
            beit::pretrained::default_beit_factory,
            cait::pretrained::default_cait_factory,
            deit::pretrained::default_deit_factory,
            driver::ImageClassifier,
            regnet::pretrained::default_regnet_factory,
            res2net::pretrained::default_res2net_factory,
            resnest::pretrained::default_resnest_factory,
            resnet::pretrained::default_resnet_factory,
            resnetv2::pretrained::default_resnetv2_factory,
            sknet::pretrained::default_sknet_factory,
            swin::{
                v1::pretrained::default_swin_v1_factory,
                v2::pretrained::default_swin_v2_factory,
            },
            vit::pretrained::default_vit_factory,
            xcit::pretrained::default_xcit_factory,
            yolo::pretrained::default_yolo_cls_factory,
        },
        support::{
            card::ImageModelCard,
            pretrained::{
                ImageConstructConfig,
                ImageKitContract,
            },
        },
    },
};

/// One image classification kit's pretrained pathway, type-erased: a
/// [`KitFactory`] that also names the kit's architectures and loads its
/// checkpoints as any kit's classifier.
///
/// Every kit's [`BuildFactory`] is one ([`image_kit_factories`] lists them).
pub trait ImageKitFactory: KitFactory {
    /// The kit's architectures, by timm's names: its prefabs'.
    fn architectures(&self) -> Vec<&'static str>;

    /// The checkpoint `name`, loaded on `device` under `policy`: the model as
    /// any kit's classifier, and its card.
    ///
    /// # Errors
    /// As [`BuildFactory::load_construct`].
    fn load(
        &self,
        name: &str,
        cache: &ResourceCache,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<(Box<dyn ImageClassifier>, ImageModelCard)>;
}

impl<C> ImageKitFactory for BuildFactory<ImageConstructConfig<C>>
where
    C: ImageKitContract + Prefabs,
    C::Model: ImageClassifier + Clone + 'static,
{
    fn architectures(&self) -> Vec<&'static str> {
        C::prefab_names()
    }

    fn load(
        &self,
        name: &str,
        cache: &ResourceCache,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<(Box<dyn ImageClassifier>, ImageModelCard)> {
        let construct = Arc::unwrap_or_clone(self.load_construct(name, cache, device, policy)?);
        Ok((Box::new(construct.model), construct.card))
    }
}

/// The image classifier a caller loads when it names none.
pub const DEFAULT_IMAGE_CLASSIFIER_MODEL: &str = "timm/resnet50.a1_in1k";

/// Every image classification kit's factory, in the order a listing shows
/// them: the conv nets, then the transformers. A new kit is one entry here.
///
/// # Errors
/// When a kit's factory doesn't build.
pub fn image_kit_factories() -> BunsenResult<Vec<Box<dyn ImageKitFactory>>> {
    Ok(vec![
        Box::new(default_resnet_factory()?),
        Box::new(default_resnetv2_factory()?),
        Box::new(default_res2net_factory()?),
        Box::new(default_resnest_factory()?),
        Box::new(default_sknet_factory()?),
        Box::new(default_regnet_factory()?),
        Box::new(default_yolo_cls_factory()?),
        Box::new(default_vit_factory()?),
        Box::new(default_deit_factory()?),
        Box::new(default_beit_factory()?),
        Box::new(default_cait_factory()?),
        Box::new(default_xcit_factory()?),
        Box::new(default_swin_v1_factory()?),
        Box::new(default_swin_v2_factory()?),
    ])
}

/// The kit a checkpoint name loads through, among `kits`: the one whose
/// catalog names it; else, for a hub repo (`hf:timm/vit_base_patch16_224.x`),
/// the one with a prefab of the repo's architecture; else the first
/// (`ResNet`, in [`image_kit_factories`]' order), whose factory then says
/// what it is missing.
///
/// # Panics
/// When `kits` is empty.
pub fn image_kit_for<'k>(
    kits: &'k [Box<dyn ImageKitFactory>],
    name: &str,
) -> &'k dyn ImageKitFactory {
    if let Some(kit) = kit_named(kits, name) {
        return kit;
    }
    let repo = name.rsplit('/').next().unwrap_or(name);
    let architecture = repo.split('.').next().unwrap_or(repo);
    kits.iter()
        .find(|kit| kit.architectures().contains(&architecture))
        .unwrap_or_else(|| kits.first().expect("an image kit"))
        .as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A catalog name loads through the kit whose catalog has it; a hub repo
    /// through the kit of its architecture; anything else through `ResNet`.
    #[test]
    fn test_image_kit_for() {
        let kits = image_kit_factories().unwrap();
        for (name, kit) in [
            ("timm/resnet50.a1_in1k", "resnet"),
            ("resnet50", "resnet"),
            ("timm/vit_base_patch16_224.augreg2_in21k_ft_in1k", "vit"),
            ("hf:timm/vit_base_patch16_224.mine", "vit"),
            ("timm/deit_base_distilled_patch16_224.fb_in1k", "deit"),
            ("hf:timm/deit3_small_patch16_224.mine", "deit"),
            ("timm/beit_base_patch16_224.in22k_ft_in22k_in1k", "beit"),
            ("hf:timm/beitv2_large_patch16_224.mine", "beit"),
            ("timm/cait_s24_224.fb_dist_in1k", "cait"),
            ("hf:timm/cait_m48_448.mine", "cait"),
            ("timm/xcit_small_12_p16_224.fb_in1k", "xcit"),
            ("hf:timm/xcit_large_24_p8_384.mine", "xcit"),
            ("timm/swin_s3_tiny_224.ms_in1k", "swin-v1"),
            ("hf:timm/swin_tiny_patch4_window7_224.mine", "swin-v1"),
            ("timm/swinv2_tiny_window8_256.ms_in1k", "swin-v2"),
            ("hf:timm/swinv2_base_window12_192.mine", "swin-v2"),
            ("timm/regnety_032.ra_in1k", "regnet"),
            ("timm/regnety_320.seer", "regnet"),
            ("hf:timm/regnetx_002.mine", "regnet"),
            ("timm/resnetv2_50x1_bit.goog_in21k_ft_in1k", "resnetv2"),
            ("hf:timm/resnetv2_50.mine", "resnetv2"),
            ("timm/res2net50_26w_4s.in1k", "res2net"),
            ("hf:timm/res2next50.mine", "res2net"),
            ("timm/resnest50d.in1k", "resnest"),
            ("hf:timm/resnest14d.mine", "resnest"),
            ("timm/skresnet18.ra_in1k", "sknet"),
            ("hf:timm/skresnext50_32x4d.mine", "sknet"),
            ("ultralytics/yolov8n-cls", "yolo-cls"),
            ("yolov8x-cls", "yolo-cls"),
            ("hf:timm/resnet18.mine", "resnet"),
            ("hf:someone/unknown", "resnet"),
        ] {
            assert_eq!(image_kit_for(&kits, name).kit(), kit, "{name}");
        }
    }

    /// Every timm architecture is a template class of its kit's family, in
    /// the built-in catalog: its contract, its `architecture` tag, and the
    /// geometry its prefab is; every timm row names its class.
    #[test]
    fn test_the_architecture_classes_are_the_prefabs() {
        use crate::{
            data::{
                catalog::{
                    CatalogName,
                    builtin_stack,
                    document::CatalogEntry,
                },
                pretrained::Prefabs,
            },
            kits::images::classification::{
                beit::BeitContractConfig,
                cait::CaitContractConfig,
                deit::DeiTContractConfig,
                regnet::RegNetContractConfig,
                res2net::Res2NetContractConfig,
                resnest::ResNeStContractConfig,
                resnet::ResNetContractConfig,
                resnetv2::ResNetV2ContractConfig,
                sknet::SKNetContractConfig,
                swin::{
                    v1::SwinV1ContractConfig,
                    v2::SwinV2ContractConfig,
                },
                vit::ViTContractConfig,
                xcit::XcitContractConfig,
            },
        };

        fn check<C>(
            stack: &crate::data::catalog::BunsenCatalogStack,
            kit: &str,
        ) -> usize
        where
            C: Prefabs + serde::Serialize + serde::de::DeserializeOwned,
        {
            for arch in C::prefab_names() {
                let name = CatalogName::parse(&format!("{kit}/{arch}")).unwrap();
                let decl = stack
                    .declaration(&name)
                    .unwrap_or_else(|| panic!("no class `{name}`"));
                let CatalogEntry::TemplateClass(class) = decl.body() else {
                    panic!("`{name}` is not a template class");
                };
                // The class's geometry reads as the kit's config, and is the
                // prefab's, field for field.
                let geometry: C = serde_json::from_value(class.args["geometry"].clone()).unwrap();
                assert_eq!(
                    serde_json::to_value(geometry).unwrap(),
                    serde_json::to_value(C::prefab(arch).unwrap()).unwrap(),
                    "{name}"
                );
                let resolved = stack.resolve_template_class(&name).unwrap();
                assert_eq!(
                    resolved.contract.and_then(|c| c.contract_path()),
                    Some(format!("{kit}-classifier")),
                    "{name}"
                );
            }
            C::prefab_names().len()
        }

        let stack = builtin_stack().unwrap();
        let classes = check::<ResNetContractConfig>(&stack, "resnet")
            + check::<RegNetContractConfig>(&stack, "regnet")
            + check::<ResNetV2ContractConfig>(&stack, "resnetv2")
            + check::<Res2NetContractConfig>(&stack, "res2net")
            + check::<ResNeStContractConfig>(&stack, "resnest")
            + check::<SKNetContractConfig>(&stack, "sknet")
            + check::<ViTContractConfig>(&stack, "vit")
            + check::<DeiTContractConfig>(&stack, "deit")
            + check::<BeitContractConfig>(&stack, "beit")
            + check::<CaitContractConfig>(&stack, "cait")
            + check::<XcitContractConfig>(&stack, "xcit")
            + check::<SwinV1ContractConfig>(&stack, "swin-v1")
            + check::<SwinV2ContractConfig>(&stack, "swin-v2");
        assert_eq!(classes, 368);

        // Every timm row names its architecture's class.
        let timm = stack
            .of_kind(crate::data::catalog::document::EntryKind::Build)
            .into_iter()
            .map(|b| b.name().clone())
            .filter(|n| n.to_string().starts_with("timm/"));
        for build in timm {
            let resolved = stack.resolve_build(&build).unwrap();
            // The dataset rows timm publishes are no classifier's.
            if !resolved
                .contract
                .as_ref()
                .and_then(CatalogName::contract_path)
                .is_some_and(|c| c.ends_with("-classifier"))
            {
                continue;
            }
            let arch = build.leaf().split('.').next().unwrap().to_string();
            assert_eq!(
                resolved.template_chain.last().map(|c| c.leaf().to_string()),
                Some(arch),
                "{build}"
            );
        }
    }

    /// Every kit is listed once, by its own name, with rows.
    #[test]
    fn test_every_kit_once() {
        let kits = image_kit_factories().unwrap();
        let names: Vec<&str> = kits.iter().map(|k| k.kit()).collect();
        assert_eq!(
            names,
            [
                "resnet", "resnetv2", "res2net", "resnest", "sknet", "regnet", "yolo-cls", "vit",
                "deit", "beit", "cait", "xcit", "swin-v1", "swin-v2"
            ]
        );
        for kit in &kits {
            assert!(!kit.rows().unwrap().is_empty(), "{}", kit.kit());
        }
    }
}
