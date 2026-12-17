//! # Constructing a nanochat pretrained
use alloc::sync::Arc;

use burn::tensor::Device;

use super::NANOCHAT_KIT;
use crate::{
    data::{
        builds::{
            BuildRef,
            ConstructInit,
        },
        resources::{
            LoadedResourceSet,
            PYTORCH,
            ResourceSet,
        },
    },
    errors::BunsenResult,
    kits::{
        language::generation::nanochat::{
            CHECKPOINT,
            META,
            NanoChatConstruct,
            interop::nanochat::{
                NanoChatMetaMirror,
                load_nanochat_gpt,
            },
            nanochat_default_policy,
        },
        support::model_config::resolve_ref_presets,
    },
};

/// How a nanochat pretrained is built: its `model_<step>.pt` read into the
/// geometry its `meta_<step>.json` gives, as the generation its state dict
/// is ([`load_nanochat_gpt`]); bundled with the positions it was trained on
/// (the meta's `sequence_len`), the ref's presets over
/// [`nanochat_default_policy`], and every file of the checkpoint by its key.
///
/// The nanochat kit's construct config: its [`ConstructInit`] hook.
/// [`default_nanochat_factory`](super::default_nanochat_factory) attaches it;
/// a caller never builds one.
#[derive(Clone, Debug)]
pub struct NanoChatConstructConfig;

impl ConstructInit for NanoChatConstructConfig {
    type Construct = NanoChatConstruct;

    const KIT: &'static str = NANOCHAT_KIT;
    const RESOLVES_PRESETS: bool = true;

    fn applied_presets(
        construct: &Self::Construct
    ) -> Option<crate::data::catalog::presets::PresetSelection> {
        Some(construct.presets.clone())
    }

    /// The hook for a `PyTorch` state dict with its meta.
    fn for_resource_set(map: &ResourceSet) -> BunsenResult<Self> {
        map.try_get(META)?;
        match map.try_get(CHECKPOINT)?.format.as_deref() {
            Some(PYTORCH) => Ok(Self),
            other => Err(crate::kits::support::pretrained::unsupported_kind(
                "nanochat",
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
        load: crate::data::formats::LoadPolicy,
    ) -> BunsenResult<Arc<NanoChatConstruct>> {
        let sequence_len = NanoChatMetaMirror::from_path(loaded.try_path(META)?)?
            .model_config
            .sequence_len;
        let (gpt, _) = load_nanochat_gpt(loaded, device, load)?;
        let policy = resolve_ref_presets(&nanochat_default_policy(), model, &Default::default())?;
        let mut bundle = NanoChatConstruct::new(gpt)
            .with_max_positions(Some(sequence_len))
            .with_policy(policy.config.clone(), policy.applied());
        for (key, part) in &loaded.parts {
            bundle = bundle.with_file(key, &part.path);
        }
        Ok(Arc::new(bundle))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::testing::ErrorMatcher;

    /// A base row's and a fine-tuned row's resources pick the hook; a
    /// checkpoint of another format (`safetensors`) is `Unsupported`.
    #[test]
    fn test_the_hook_follows_the_kind() {
        NanoChatConstructConfig::for_resource_set(
            &crate::data::catalog::ProcessCatalog::get()
                .unwrap()
                .build("nanochat-students/base-d20")
                .unwrap()
                .resource_set(),
        )
        .unwrap();
        NanoChatConstructConfig::for_resource_set(
            &crate::data::catalog::ProcessCatalog::get()
                .unwrap()
                .build("nitishpandey04/nanochat-d18-sft")
                .unwrap()
                .resource_set(),
        )
        .unwrap();

        let mut safetensors = crate::data::catalog::ProcessCatalog::get()
            .unwrap()
            .build("nanochat-students/base-d20")
            .unwrap()
            .resource_set();
        safetensors.resources.get_mut(CHECKPOINT).unwrap().format = Some("safetensors".to_string());
        ErrorMatcher::unsupported()
            .message_contains("safetensors")
            .assert_err(&NanoChatConstructConfig::for_resource_set(&safetensors));
    }
}
