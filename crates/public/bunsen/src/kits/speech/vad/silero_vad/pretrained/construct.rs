//! # Constructing a Silero VAD pretrained

use alloc::sync::Arc;

use burn::tensor::Device;

use crate::{
    data::{
        builds::{
            BuildRef,
            ConstructInit,
        },
        catalog::presets::ResolvedPresetSet,
        resources::{
            LoadedResourceSet,
            ResourceSet,
        },
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::{
        speech::vad::silero_vad::{
            SileroConstruct,
            SileroPolicy,
            SileroVadCollection,
            interop::{
                burn_onnx,
                silero_vad,
            },
            pretrained::{
                BURNPACK,
                CHECKPOINT,
                SAFETENSORS,
                SILERO_KIT,
            },
        },
        support::model_config::resolve_ref_presets,
    },
};

/// How a Silero checkpoint is read, by its resource set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SileroReader {
    /// A burnpack under [`BURNPACK`] ([`crate::data::resources::BURNPACK`]):
    /// both sample-rate branches, keyed as `burn-onnx` names the ONNX graph's
    /// nodes.
    #[default]
    Burnpack,

    /// Upstream's 16 kHz state dict under [`CHECKPOINT`]
    /// ([`SAFETENSORS`]), read through
    /// [`silero_vad_rekey`](crate::kits::speech::vad::silero_vad::interop::silero_vad::silero_vad_rekey).
    /// Needs the `store` feature.
    Safetensors,
}

/// How a Silero pretrained is built: its checkpoint read by the
/// [`SileroReader`] its map calls for, into a [`SileroVadCollection`]: both
/// branches from a burnpack, the 16 kHz branch from upstream's safetensors;
/// and its [`SileroPolicy`] resolved through the row's presets, as the
/// lookup asked. Together, a [`SileroConstruct`].
///
/// The Silero kit's construct config: its [`ConstructInit`] hook.
/// [`default_silero_factory`](super::default_silero_factory) attaches it;
/// a caller never builds one.
#[derive(Clone, Debug, Default)]
pub struct SileroConstructConfig {
    /// The checkpoint's reader.
    pub reader: SileroReader,
}

impl SileroConstructConfig {
    /// The hook, reading a burnpack.
    pub fn new() -> Self {
        Self::default()
    }
}

impl ConstructInit for SileroConstructConfig {
    type Construct = SileroConstruct;

    const KIT: &'static str = SILERO_KIT;
    const RESOLVES_PRESETS: bool = true;

    fn applied_presets(
        construct: &Self::Construct
    ) -> Option<crate::data::catalog::presets::PresetSelection> {
        Some(construct.presets.clone())
    }

    /// The reader for the map's checkpoint: a burnpack under [`BURNPACK`],
    /// or upstream's safetensors under [`CHECKPOINT`].
    ///
    /// # Errors
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
    /// map with neither, or a checkpoint of another kind.
    fn for_resource_set(map: &ResourceSet) -> BunsenResult<Self> {
        let reader = if let Some(r) = map.get(BURNPACK) {
            match r.format.as_deref() {
                None | Some(crate::data::resources::BURNPACK) => SileroReader::Burnpack,
                other => {
                    return Err(crate::kits::support::pretrained::unsupported_kind(
                        "Silero", "burnpack", other,
                    ));
                }
            }
        } else if let Some(r) = map.get(CHECKPOINT) {
            match r.format.as_deref() {
                Some(SAFETENSORS) => SileroReader::Safetensors,
                other => {
                    return Err(crate::kits::support::pretrained::unsupported_kind(
                        "Silero",
                        "checkpoint",
                        other,
                    ));
                }
            }
        } else {
            return Err(BunsenError::unsupported(format!(
                "a Silero resource set needs a `{BURNPACK}` or a `{CHECKPOINT}`"
            )));
        };
        Ok(Self { reader })
    }

    /// Reads the checkpoint: a burnpack into the standard 16 kHz and 8 kHz
    /// models, upstream's safetensors into the 16 kHz one. The policy is the
    /// row's presets over [`SileroPolicy`]'s default, as the lookup asked
    /// ([`resolve_ref_presets`]).
    fn try_init(
        &self,
        model: &BuildRef,
        loaded: &LoadedResourceSet,
        device: &Device,
        load: crate::data::formats::LoadPolicy,
    ) -> BunsenResult<Arc<SileroConstruct>> {
        let policy = resolve_ref_presets(
            &SileroPolicy::default(),
            model,
            &ResolvedPresetSet::default(),
        )?;
        let vads = match self.reader {
            SileroReader::Burnpack => burn_onnx::load_silero_vad_collection_from_burnpack_path(
                loaded.try_path(BURNPACK)?,
                device,
            )?,
            SileroReader::Safetensors => SileroVadCollection::from_16khz(
                silero_vad::load_silero_vad_16khz_from_path(loaded.try_path(CHECKPOINT)?, device)?,
            ),
        };
        // The files' precision (f32), or wider as the policy asks.
        let vads = load.place(vads, device, |_| true)?;
        Ok(Arc::new(SileroConstruct {
            presets: policy.applied(),
            policy: policy.config,
            vads,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::{
        BunsenBlame,
        testing::ErrorMatcher,
    };

    /// The hook names its kit, and follows the map's checkpoint.
    #[test]
    fn test_the_hook_follows_the_map() {
        assert_eq!(<SileroConstructConfig as ConstructInit>::KIT, "silero_vad");
        assert_eq!(SileroConstructConfig::new().reader, SileroReader::Burnpack);

        assert_eq!(
            SileroConstructConfig::for_resource_set(
                &crate::data::catalog::ProcessCatalog::get()
                    .unwrap()
                    .build("vad-16k")
                    .unwrap()
                    .resource_set()
            )
            .unwrap()
            .reader,
            SileroReader::Safetensors
        );
        // A burnpack given by path: unlabeled, read as a burnpack.
        let mut burnpack = crate::data::resources::ResourceSet::new("a burnpack");
        burnpack.insert(crate::data::resources::Resource::given(
            BURNPACK,
            "/models/silero_vad.bpk",
        ));
        assert_eq!(
            SileroConstructConfig::for_resource_set(&burnpack)
                .unwrap()
                .reader,
            SileroReader::Burnpack
        );
    }

    /// `silero/vad-16k`'s `vad-policy` axis: upstream's policy by default,
    /// `faster-whisper`'s by name, resolved with nothing fetched.
    #[test]
    fn test_the_vad_policy_presets() {
        use crate::kits::speech::vad::{
            VoiceActivityFilterConfig,
            silero_vad::pretrained::default_silero_factory,
        };

        let factory = default_silero_factory().unwrap();
        let policy = |spec: &str| {
            factory
                .resolve_presets(spec, &SileroPolicy::default())
                .unwrap()
        };

        let silero = policy("silero/vad-16k");
        assert_eq!(silero.presets, ["silero"]);
        assert_eq!(
            silero.config.vad,
            VoiceActivityFilterConfig::new()
                .with_min_speech_ms(250)
                .with_min_silence_ms(100)
                .with_speech_pad_ms(30)
        );
        assert_eq!(policy("silero/vad-16k[silero]"), silero);

        let fw = policy("Silero/VAD-16K[Faster-Whisper]");
        assert_eq!(fw.presets, ["faster-whisper"]);
        assert_eq!(fw.config.vad, VoiceActivityFilterConfig::new());

        let patched = policy("silero/vad-16k{vad: {threshold: 0.6}}");
        assert_eq!(patched.presets, ["silero"]);
        assert_eq!(patched.config.vad.threshold, 0.6);
        assert_eq!(patched.config.vad.min_silence_ms, 100);

        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .message_contains("vad-policy")
            .assert_err(&factory.resolve_presets(
                "silero/vad-16k[silero,faster-whisper]",
                &SileroPolicy::default(),
            ));
    }
}
