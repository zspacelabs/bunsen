//! # Constructing a `VoxCPM` pretrained

use alloc::{
    format,
    string::String,
    sync::Arc,
    vec::Vec,
};
use std::path::Path;

use burn::tensor::{
    Device,
    FloatDType,
};

use super::{
    CHECKPOINT,
    CONFIG,
    SAFETENSORS,
    TOKENIZER,
    VOCODER,
    VOICES,
    VOXCPM_KIT,
};
use crate::{
    blocks::signals::DacDecoder,
    burner::module::ModuleInit,
    data::{
        builds::{
            BuildRef,
            ConstructInit,
        },
        formats::{
            LoadPolicy,
            SafetensorsCheckpoint,
            stored_float_dtype,
        },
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
        speech::tts::voxcpm::{
            VoxCpmConstruct,
            VoxCpmPromptConfig,
            VoxCpmTakeConfig,
            blocks::{
                VoxCpmModel,
                VoxCpmModelConfig,
                VoxCpmVocoderConfig,
            },
            driver::VoxCpmEngineConfig,
            interop::caramel::{
                CaramelConfigMirror,
                caramel_vocoder_config,
                load_caramel_model_tensors,
                load_caramel_vocoder_tensors,
                read_caramel_voices,
            },
        },
        support::pretrained::unsupported_kind,
    },
};

/// How a Caramel pretrained is built, through
/// [`interop::caramel`](crate::kits::speech::tts::voxcpm::interop::caramel):
/// `config.json` (Caramel's own schema) gives the acoustic model's geometry
/// and, at the width the vocoder file gives, the vocoder's; the checkpoint
/// and the vocoder file load into them whole, each in the dtype the load
/// policy resolves its stored dtype to (the model is bf16 in its file, the
/// vocoder f32); the stock voices are read; the languages are the row's
/// ([`caramel_languages`]); the prompt layout and the take are Caramel-2's
/// release's
/// ([`VoxCpmPromptConfig::caramel`](crate::kits::speech::tts::voxcpm::VoxCpmPromptConfig::caramel),
/// [`VoxCpmTakeConfig`]'s defaults); the tokenizer is handed back as a path.
/// Together, a [`VoxCpmConstruct`].
///
/// The `caramel` loader of the `VoxCPM` kit: its [`ConstructInit`] hook.
/// [`default_caramel_factory`](super::default_caramel_factory) attaches it; a
/// caller never builds one.
#[derive(Clone, Debug, Default)]
pub struct CaramelConstructConfig;

impl ConstructInit for CaramelConstructConfig {
    type Construct = VoxCpmConstruct;

    const KIT: &'static str = VOXCPM_KIT;

    /// # Errors
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
    /// resource set without a safetensors checkpoint, vocoder and voices, a
    /// config and a tokenizer.
    fn for_resource_set(map: &ResourceSet) -> BunsenResult<Self> {
        for (key, format) in [
            (CHECKPOINT, Some(SAFETENSORS)),
            (VOCODER, Some(SAFETENSORS)),
            (VOICES, Some(SAFETENSORS)),
            (CONFIG, None),
            (TOKENIZER, None),
        ] {
            let Some(resource) = map.get(key) else {
                return Err(BunsenError::unsupported(format!(
                    "a Caramel resource set needs a `{key}`"
                )));
            };
            if let (Some(want), Some(got)) = (format, resource.format.as_deref())
                && want != got
            {
                return Err(unsupported_kind("Caramel", key, Some(got)));
            }
        }
        Ok(Self)
    }

    fn try_init(
        &self,
        build: &BuildRef,
        loaded: &LoadedResourceSet,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<Arc<VoxCpmConstruct>> {
        let config_path = loaded.try_path(CONFIG)?;
        let config = CaramelConfigMirror::from_path(config_path)?;
        let model_config = config
            .model_config()
            .map_err(|e| e.context(config_path.display()))?;
        let model = load_model(loaded.try_path(CHECKPOINT)?, &model_config, device, policy)?;
        let (vocoder, vocoder_config) =
            load_vocoder(loaded.try_path(VOCODER)?, &config, device, policy)?;
        let voices_path = loaded.try_path(VOICES)?;
        let voices = read_caramel_voices(
            SafetensorsCheckpoint::single(voices_path).tensors()?,
            &model_config,
            device,
        )
        .map_err(|e| e.context(voices_path.display()))?;
        Ok(Arc::new(VoxCpmConstruct {
            model,
            model_config,
            vocoder,
            vocoder_config,
            prompt: VoxCpmPromptConfig::caramel(),
            take: VoxCpmTakeConfig::new(),
            sample_rate: config.sample_rate,
            voices,
            languages: caramel_languages(build)?,
            tokenizer: loaded.try_path(TOKENIZER)?.to_path_buf(),
        }))
    }
}

/// The catalog tag a Caramel build's languages are read from.
pub const CARAMEL_LANGUAGE_TAG: &str = "language";

/// The languages a Caramel build speaks: its catalog row's
/// [`language`](CARAMEL_LANGUAGE_TAG) tag, in order (the first its default);
/// for a given resource set, or a row without the tag, Caramel-2's
/// ([`VoxCpmEngineConfig`]'s default, `en`).
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) for a tag
/// that is not a list of language tags.
pub fn caramel_languages(model: &BuildRef) -> BunsenResult<Vec<String>> {
    let Some(value) = model
        .build()
        .and_then(|(_, build)| build.tag(CARAMEL_LANGUAGE_TAG))
    else {
        return Ok(VoxCpmEngineConfig::new().languages);
    };
    value
        .as_array()
        .and_then(|tags| {
            tags.iter()
                .map(|tag| tag.as_str().map(String::from))
                .collect::<Option<Vec<_>>>()
        })
        .ok_or_else(|| {
            BunsenError::malformed(format!(
                "{}: the `{CARAMEL_LANGUAGE_TAG}` tag {value} is not a list of language tags",
                model.id()
            ))
        })
}

/// The dtype `policy` resolves the floats of `tensors` to on `device`: their
/// stored dtype's resolution (f32 for a file without floats).
fn resolved_dtype(
    tensors: &[burn::store::burn_pack::Tensor],
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<FloatDType> {
    let stored = stored_float_dtype(tensors).unwrap_or(FloatDType::F32);
    policy.resolve(stored, device, |_| true)
}

/// The acoustic model of `config`, the checkpoint at `path` loaded into it
/// whole, in the dtype `policy` resolves its stored dtype to.
///
/// # Errors
/// When the file can't be read, the model doesn't build, and as
/// [`load_caramel_model_tensors`]; each naming the file.
fn load_model(
    path: &Path,
    config: &VoxCpmModelConfig,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<VoxCpmModel> {
    let at = |e: BunsenError| e.context(path.display());
    let tensors = SafetensorsCheckpoint::single(path).tensors().map_err(at)?;
    let dtype = resolved_dtype(&tensors, device, policy)?;
    let mut model: VoxCpmModel = config.try_init(device)?;
    load_caramel_model_tensors(&mut model, tensors, Some(dtype)).map_err(at)?;
    Ok(model)
}

/// The vocoder of `config` at the width the vocoder file at `path` gives
/// ([`caramel_vocoder_config`]), the file loaded into it whole, in the dtype
/// `policy` resolves its stored dtype to; with its config.
///
/// # Errors
/// When the file can't be read, the vocoder doesn't build, as
/// [`caramel_vocoder_config`] and [`load_caramel_vocoder_tensors`]; each
/// naming the file.
fn load_vocoder(
    path: &Path,
    config: &CaramelConfigMirror,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<(DacDecoder, VoxCpmVocoderConfig)> {
    let at = |e: BunsenError| e.context(path.display());
    let tensors = SafetensorsCheckpoint::single(path).tensors().map_err(at)?;
    let vocoder_config = caramel_vocoder_config(config, &tensors).map_err(at)?;
    let dtype = resolved_dtype(&tensors, device, policy)?;
    let mut vocoder: DacDecoder = vocoder_config.try_init(device)?;
    load_caramel_vocoder_tensors(&mut vocoder, tensors, Some(dtype)).map_err(at)?;
    Ok((vocoder, vocoder_config))
}

#[cfg(test)]
mod tests {
    use alloc::{
        collections::BTreeMap,
        string::{
            String,
            ToString,
        },
        vec::Vec,
    };

    use burn::{
        store::{
            ModuleSnapshot,
            bridge,
        },
        tensor::{
            DType,
            TensorData,
        },
    };

    use super::*;
    use crate::{
        data::resources::{
            Provenance,
            ResolvedResource,
        },
        errors::testing::ErrorMatcher,
        kits::speech::tts::voxcpm::{
            CARAMEL_PAUSE_TAGS,
            testing::VoxCpmToy,
        },
        support::testing::{
            cpu_device,
            testdata,
        },
    };

    /// The hook takes the catalog row's resource set, and refuses one that
    /// lacks a part, or holds a vocoder that is not safetensors.
    #[test]
    fn test_the_hook_follows_the_map() {
        let map = crate::data::catalog::ProcessCatalog::get()
            .unwrap()
            .build("caramel-2")
            .unwrap()
            .resource_set();
        CaramelConstructConfig::for_resource_set(&map).unwrap();
        let mut partial = ResourceSet::new("no vocoder");
        for key in [CHECKPOINT, CONFIG, TOKENIZER, VOICES] {
            partial.insert(map.get(key).unwrap().clone());
        }
        ErrorMatcher::unsupported().assert_err(&CaramelConstructConfig::for_resource_set(&partial));
        let mut vocoder = map.get(VOCODER).unwrap().clone();
        vocoder.format = Some("pt".to_string());
        partial.insert(vocoder);
        ErrorMatcher::unsupported()
            .message_contains("`vocoder`")
            .assert_err(&CaramelConstructConfig::for_resource_set(&partial));
    }

    /// Each tensor of `module`, by its record path.
    fn records(module: &impl ModuleSnapshot) -> BTreeMap<String, TensorData> {
        module
            .collect(None, None, false)
            .iter()
            .map(|t| {
                (
                    t.name.clone(),
                    bridge::to_data(t).expect("a module's tensor"),
                )
            })
            .collect()
    }

    /// The toy release's files (in the release's layouts, the model in bf16)
    /// build the construct the kit's toy tests run on: widened to f32, the
    /// model's and the vocoder's tensors are the toy's, with the voices,
    /// Caramel-2's prompt and take, the sample rate and the tokenizer's path;
    /// as stored, the model is bf16 and the vocoder f32; a set without its
    /// voices is refused.
    #[test]
    fn test_the_hook_builds_the_toy() {
        let dir = testdata!("voxcpm");
        let device = cpu_device();
        let file = |key: &str, name: &str| {
            (
                key.to_string(),
                ResolvedResource {
                    path: dir.join(name),
                    provenance: Provenance::LocalDir,
                },
            )
        };
        let loaded = LoadedResourceSet {
            map: ResourceSet::new("toy caramel"),
            parts: [
                file(CHECKPOINT, "toy.model.safetensors"),
                file(CONFIG, "toy.config.json"),
                file(TOKENIZER, "toy.tokenizer.json"),
                file(VOCODER, "toy.vocoder.safetensors"),
                file(VOICES, "toy.voices.safetensors"),
            ]
            .into_iter()
            .collect(),
        };
        let model = BuildRef::Given(ResourceSet::new("toy caramel"));
        let init = |loaded: &LoadedResourceSet, policy: LoadPolicy| {
            CaramelConstructConfig.try_init(&model, loaded, &device, policy)
        };
        let construct = init(&loaded, LoadPolicy::min_precision(FloatDType::F32)).unwrap();

        let toy = VoxCpmToy::load(&dir, &device);
        assert_eq!(records(&construct.model), records(&toy.model()));
        assert_eq!(records(&construct.vocoder), records(&toy.vocoder()));
        assert_eq!(construct.vocoder_config.rates, toy.vocoder_config().rates);
        assert_eq!(construct.sample_rate, toy.config.sample_rate);
        assert_eq!(
            construct.voices.keys().collect::<Vec<_>>(),
            toy.voices.keys().collect::<Vec<_>>()
        );
        for (name, voice) in &construct.voices {
            assert_eq!(records(voice), records(&toy.voice(name)), "{name}");
        }
        assert_eq!(construct.prompt.tags.len(), CARAMEL_PAUSE_TAGS.len());
        assert_eq!(construct.take.min_len, VoxCpmTakeConfig::new().min_len);
        assert_eq!(construct.tokenizer, dir.join("toy.tokenizer.json"));
        assert_eq!(
            construct.languages,
            ["en"],
            "a given set speaks Caramel-2's"
        );

        // As stored: the model keeps its file's bf16, the vocoder its f32.
        let stored = init(&loaded, LoadPolicy::load_as_stored()).unwrap();
        let all_in = |records: BTreeMap<String, TensorData>, dtype: DType| {
            records.values().all(|data| data.dtype() == dtype)
        };
        assert!(all_in(records(&stored.model), DType::BF16));
        assert!(all_in(records(&stored.vocoder), DType::F32));

        let mut broken = loaded.clone();
        broken.parts.remove(VOICES);
        ErrorMatcher::absent().assert_err(&init(&broken, LoadPolicy::load_as_stored()));
    }
}
