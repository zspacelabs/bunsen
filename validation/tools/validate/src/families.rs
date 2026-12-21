//! The validation crates' groups and families, by the kits' code: a family's
//! test path (`models.yml`'s `group::family`) is the group of the model its
//! kit builds and, for a language model's row, its language model family,
//! else the kit's name; each of its rows is a row of that kit.
//!
//! A row's kit is the kit whose catalog names it, of every task's kits
//! ([`row_kit`]). A kit's group is its model type's ([`ModelGroup`]), read
//! from the kit's construct ([`ConstructInit::Construct`]) by [`KIT_GROUPS`]:
//! the images kits' models are block families (`ConvNetModel` is
//! `conv_net`), the transformers LM kits' an `LmDecoderModel` (`lm_decoder`)
//! or a model of their own (`Mllama`, `mllama`), and a kit whose model is its
//! own (nanochat's, Laya's, the speech kits') is a group of its own, named
//! for its family. A row's language model family is bunsen's
//! ([`lm_family_of`]): the family whose catalog family groups hold it
//! (`olmo`, for `allenai/olmicro` and `allenai/olmoe`). [`check_families`]
//! holds `models.yml` to them.

use bunsen::{
    blocks::{
        images::models::{
            conv_net::ConvNetModel,
            dense_prediction::DensePredictionModel,
        },
        transformers::models::{
            language_decoder::LmDecoderModel,
            staged_vision_encoder::StagedVisionEncoderModel,
            vision_encoder::VisionEncoderModel,
        },
    },
    data::{
        builds::{
            ConstructInit,
            KitFactory,
        },
        catalog::ResolvedBuild,
    },
    errors::BunsenResult,
    kits::{
        images::{
            classification::{
                beit::BEiTContractConfig,
                cait::CaiTContractConfig,
                deit::DeiTContractConfig,
                pretrained::image_kit_factories,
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
                xcit::XCiTContractConfig,
                yolo::YoloClassifierContractConfig,
            },
            depth::{
                depth_anything::DepthAnythingContractConfig,
                pretrained::depth_kit_factories,
                yolo::YoloDepthEstimatorContractConfig,
            },
            detection::{
                pretrained::detector_kit_factories,
                yolo::YoloDetectorContractConfig,
            },
            segmentation::{
                pretrained::segmenter_kit_factories,
                yolo::YoloSemanticSegmenterContractConfig,
            },
            support::{
                card::ImageModelConstruct,
                pretrained::ImageConstructConfig,
            },
        },
        language::{
            decision::{
                laya::{
                    LayaConstruct,
                    pretrained::LayaConstructConfig,
                },
                pretrained::decision_kit_factories,
            },
            generation::{
                attention_lm::pretrained::{
                    LlamaConstructConfig,
                    OlmoeConstructConfig,
                    Qwen3ConstructConfig,
                },
                gemma::pretrained::GemmaConstructConfig,
                hybrid_lm::pretrained::{
                    OlmicroConstructConfig,
                    Qwen3_5ConstructConfig,
                },
                mllama::{
                    blocks::Mllama,
                    pretrained::{
                        MllamaConstructConfig,
                        default_mllama_factory,
                    },
                },
                nanochat::{
                    blocks::NanoChatGpt,
                    pretrained::NanoChatConstructConfig,
                },
                pretrained::{
                    lm_family_of,
                    lm_kit_factories,
                },
            },
        },
        speech::{
            asr::{
                parakeet::{
                    ParakeetConstruct,
                    pretrained::ParakeetConstructConfig,
                },
                pretrained::asr_kit_factories,
                qwen3_asr::{
                    Qwen3AsrConstruct,
                    pretrained::Qwen3AsrConstructConfig,
                },
                voxtral::{
                    VoxtralConstruct,
                    pretrained::VoxtralConstructConfig,
                },
                whisper::{
                    WhisperConstruct,
                    pretrained::WhisperConstructConfig,
                },
            },
            diarization::{
                pretrained::diarizer_kit_factories,
                sortformer::{
                    SortformerConstruct,
                    pretrained::SortformerConstructConfig,
                },
            },
            tts::{
                pretrained::tts_kit_factories,
                qwen3_tts::{
                    Qwen3TtsConstruct,
                    pretrained::Qwen3TtsConstructConfig,
                },
                zonos3::{
                    Zonos3Construct,
                    pretrained::Zonos3ConstructConfig,
                },
            },
            vad::{
                pretrained::vad_kit_factories,
                silero_vad::{
                    SileroConstruct,
                    pretrained::SileroConstructConfig,
                },
            },
        },
        support::construct::LmConstruct,
    },
};

use crate::schedule::ValidationSchedule;

/// The group of a kit's construct: the model type it holds, the group the
/// validation crates' test paths name (`ConvNetModel`'s `conv_net`).
pub trait ModelGroup {
    /// The group, as a test path's segment.
    const GROUP: &'static str;
}

impl ModelGroup for ConvNetModel {
    const GROUP: &'static str = "conv_net";
}

impl ModelGroup for VisionEncoderModel {
    const GROUP: &'static str = "vision_encoder";
}

impl ModelGroup for StagedVisionEncoderModel {
    const GROUP: &'static str = "staged_vision_encoder";
}

impl ModelGroup for DensePredictionModel {
    const GROUP: &'static str = "dense_prediction";
}

impl ModelGroup for LmDecoderModel {
    const GROUP: &'static str = "lm_decoder";
}

impl ModelGroup for Mllama {
    const GROUP: &'static str = "mllama";
}

impl ModelGroup for NanoChatGpt {
    const GROUP: &'static str = "nanochat";
}

/// An image kit's construct: its model's group.
impl<M: ModelGroup> ModelGroup for ImageModelConstruct<M> {
    const GROUP: &'static str = M::GROUP;
}

/// A transformers LM kit's construct: its model's group.
impl<M: ModelGroup> ModelGroup for LmConstruct<M> {
    const GROUP: &'static str = M::GROUP;
}

/// The constructs of the kits whose model is their own: each a group of its
/// own, named for its family.
macro_rules! own_group {
    ($($construct:ty => $group:literal,)*) => {
        $(
            impl ModelGroup for $construct {
                const GROUP: &'static str = $group;
            }
        )*
    };
}

own_group! {
    LayaConstruct => "laya",
    WhisperConstruct => "whisper",
    ParakeetConstruct => "parakeet",
    Qwen3AsrConstruct => "qwen3_asr",
    VoxtralConstruct => "voxtral",
    SortformerConstruct => "sortformer",
    SileroConstruct => "silero_vad",
    Qwen3TtsConstruct => "qwen3_tts",
    Zonos3Construct => "zonos3",
}

/// A kit, by its name ([`ConstructInit::KIT`]), and its group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KitGroup {
    /// The kit's name: its rows' `kit` tag (`resnet`).
    pub kit: &'static str,
    /// Its group ([`ModelGroup::GROUP`] of its construct).
    pub group: &'static str,
}

/// Kit `C`'s name and its construct's group.
const fn kit_group<C>() -> KitGroup
where
    C: ConstructInit,
    C::Construct: ModelGroup,
{
    KitGroup {
        kit: C::KIT,
        group: <C::Construct as ModelGroup>::GROUP,
    }
}

/// Every kit's group, by its construct's model type.
pub const KIT_GROUPS: &[KitGroup] = &[
    kit_group::<ImageConstructConfig<ResNetContractConfig>>(),
    kit_group::<ImageConstructConfig<ResNetV2ContractConfig>>(),
    kit_group::<ImageConstructConfig<Res2NetContractConfig>>(),
    kit_group::<ImageConstructConfig<ResNeStContractConfig>>(),
    kit_group::<ImageConstructConfig<SKNetContractConfig>>(),
    kit_group::<ImageConstructConfig<RegNetContractConfig>>(),
    kit_group::<ImageConstructConfig<YoloClassifierContractConfig>>(),
    kit_group::<ImageConstructConfig<ViTContractConfig>>(),
    kit_group::<ImageConstructConfig<DeiTContractConfig>>(),
    kit_group::<ImageConstructConfig<BEiTContractConfig>>(),
    kit_group::<ImageConstructConfig<CaiTContractConfig>>(),
    kit_group::<ImageConstructConfig<XCiTContractConfig>>(),
    kit_group::<ImageConstructConfig<SwinV1ContractConfig>>(),
    kit_group::<ImageConstructConfig<SwinV2ContractConfig>>(),
    kit_group::<ImageConstructConfig<YoloDetectorContractConfig>>(),
    kit_group::<ImageConstructConfig<YoloSemanticSegmenterContractConfig>>(),
    kit_group::<ImageConstructConfig<YoloDepthEstimatorContractConfig>>(),
    kit_group::<ImageConstructConfig<DepthAnythingContractConfig>>(),
    kit_group::<Qwen3ConstructConfig>(),
    kit_group::<Qwen3_5ConstructConfig>(),
    kit_group::<GemmaConstructConfig>(),
    kit_group::<LlamaConstructConfig>(),
    kit_group::<OlmicroConstructConfig>(),
    kit_group::<OlmoeConstructConfig>(),
    kit_group::<MllamaConstructConfig>(),
    kit_group::<NanoChatConstructConfig>(),
    kit_group::<LayaConstructConfig>(),
    kit_group::<WhisperConstructConfig>(),
    kit_group::<ParakeetConstructConfig>(),
    kit_group::<Qwen3AsrConstructConfig>(),
    kit_group::<VoxtralConstructConfig>(),
    kit_group::<SortformerConstructConfig>(),
    kit_group::<SileroConstructConfig>(),
    kit_group::<Qwen3TtsConstructConfig>(),
    kit_group::<Zonos3ConstructConfig>(),
];

/// The group of kit `kit`, by [`KIT_GROUPS`].
pub fn kit_group_of(kit: &str) -> Option<&'static str> {
    KIT_GROUPS.iter().find(|k| k.kit == kit).map(|k| k.group)
}

/// Every task's kits: the factories of each kit table, and Mllama's, which
/// the LM table leaves out.
///
/// # Errors
/// As a kit table's.
pub fn every_kit() -> BunsenResult<Vec<Box<dyn KitFactory>>> {
    macro_rules! erased {
        ($($table:expr),* $(,)?) => {{
            let mut kits: Vec<Box<dyn KitFactory>> = Vec::new();
            $(kits.extend($table?.into_iter().map(|k| k as Box<dyn KitFactory>));)*
            kits
        }};
    }
    Ok(erased![
        image_kit_factories(),
        detector_kit_factories(),
        segmenter_kit_factories(),
        depth_kit_factories(),
        lm_kit_factories(),
        Ok::<_, bunsen::errors::BunsenError>(vec![Box::new(default_mllama_factory())]),
        decision_kit_factories(),
        asr_kit_factories(),
        diarizer_kit_factories(),
        vad_kit_factories(),
        tts_kit_factories(),
    ])
}

/// The kit whose catalog names `row` (a row at a revision, `m@rev`, by its
/// row), among `kits`; with the row.
pub fn row_kit(
    kits: &[Box<dyn KitFactory>],
    row: &str,
) -> Option<(&'static str, ResolvedBuild)> {
    let row = row.split('@').next().unwrap_or(row);
    kits.iter().find_map(|kit| match kit.lookup(row) {
        Ok((provider, build)) if provider == "catalog" => Some((kit.kit(), build)),
        _ => None,
    })
}

/// The second segment of the test path of `build`, a row of kit `kit`: its
/// language model family's name ([`lm_family_of`]), else the kit's name.
pub fn row_family(
    kit: &'static str,
    build: &ResolvedBuild,
) -> &'static str {
    lm_family_of(build).map_or(kit, |family| family.name)
}

/// What [`check_families`] finds.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct FamilyReport {
    /// What the kits' code does not say: a family whose test path is not its
    /// rows' kit's group and [`row_family`], a kit with no group in
    /// [`KIT_GROUPS`].
    pub problems: Vec<String>,

    /// The models no kit's catalog names, as `crate: model` (a schedule
    /// entry that is not a row, Sortformer's speakers over the ASR engines),
    /// whose family is the schedule's alone.
    pub unplaced: Vec<String>,
}

/// `schedule`'s families held to its kits' code ([`FamilyReport`]).
///
/// # Errors
/// As [`every_kit`].
pub fn check_families(schedule: &ValidationSchedule) -> Result<FamilyReport, String> {
    let kits = every_kit().map_err(|e| format!("the kits' tables: {e:#}"))?;
    let mut report = FamilyReport::default();
    let problems = &mut report.problems;
    for kit in &kits {
        if kit_group_of(kit.kit()).is_none() {
            problems.push(format!("kit `{}` has no group in KIT_GROUPS", kit.kit()));
        }
    }
    for (krate, spec) in &schedule.crates {
        for (family, model, _) in spec.models() {
            let mut levels = family.split("::");
            let (group, name) = (
                levels.next().unwrap_or_default(),
                levels.next().unwrap_or_default(),
            );
            let Some((kit, build)) = row_kit(&kits, model) else {
                report.unplaced.push(format!("{krate}: {model}"));
                continue;
            };
            let kit_group = kit_group_of(kit).unwrap_or("?");
            let row_family = row_family(kit, &build);
            if (kit_group, row_family) != (group, name) {
                report.problems.push(format!(
                    "{krate}: {model} is under `{family}`, and its kit `{kit}` places it under \
                     `{kit_group}::{row_family}`"
                ));
            }
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every scheduled row is under its kit's group and its language model
    /// family or kit name, and every kit has a group; a language model's row
    /// is placed by its family, whatever its kit.
    #[test]
    fn test_families_are_the_kits() {
        let schedule =
            ValidationSchedule::load(&crate::validation_dir().join("models.yml")).unwrap();
        let report = check_families(&schedule).unwrap();
        assert_eq!(report.problems, Vec::<String>::new());
        assert_eq!(report.unplaced, ["diarization: sortformer-speakers"]);
        assert_eq!(kit_group_of("resnet"), Some("conv_net"));
        assert_eq!(kit_group_of("swin_v2"), Some("staged_vision_encoder"));
        assert_eq!(kit_group_of("yolo_det"), Some("dense_prediction"));
        assert_eq!(kit_group_of("attention_lm"), Some("lm_decoder"));
        assert_eq!(kit_group_of("hybrid_lm"), Some("lm_decoder"));
        assert_eq!(kit_group_of("mllama"), Some("mllama"));
        assert_eq!(kit_group_of("whisper"), Some("whisper"));
        let kits = every_kit().unwrap();
        for (row, kit, family) in [
            ("olmoe-1b-7b-0125", "attention_lm", "olmo"),
            ("olmicro-275m-base", "hybrid_lm", "olmo"),
            ("qwen3.5-0.8b", "hybrid_lm", "qwen3_5"),
            ("llama-3.2-1b-instruct", "attention_lm", "llama"),
            ("qwen3-0.6b", "attention_lm", "qwen3"),
            ("llama-3.2-11b-vision-instruct", "mllama", "mllama"),
            ("nanochat-d20-rl", "nanochat", "nanochat"),
            ("timm/resnet50.a1_in1k", "resnet", "resnet"),
        ] {
            let (found, build) = row_kit(&kits, row).unwrap();
            assert_eq!(found, kit, "{row}");
            assert_eq!(row_family(found, &build), family, "{row}");
        }
    }
}
