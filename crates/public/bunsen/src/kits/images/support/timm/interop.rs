//! # `timm` interop: a timm repo's `config.json`
//!
//! What a timm hub repo (`timm/<architecture>.<tag>`) says of its model, in
//! its `config.json`: the architecture's registered name, the class count,
//! and the `pretrained_cfg` its weights were published with: the eval
//! transform, among others. A kit maps the architecture onto its own config
//! (`resnet::interop::timm`); the transform is every image kit's.
//!
//! - **Mirror:** [`TimmModelConfigMirror`], with its
//!   [`TimmPretrainedCfgMirror`]; upstream's field names.
//! - **Conversion:** [`TimmPretrainedCfgMirror::eval_transform_config`].
//! - **Reading:** [`timm_model_config_from_path`] and
//!   [`timm_model_config_from_str`].
//! - **Contract:** [`TIMM_CLASSIFIER_CONTRACT`], `timm-classifier`: the
//!   abstract build-catalog contract every timm classifier kit's contract
//!   extends, the slots for a hub repo's `config.json`, the class labels and
//!   the eval transform.

use alloc::format;
use std::path::Path;

use serde::Deserialize;

use crate::{
    blocks::images::models::conv_net::GlobalPool2dConfig,
    data::catalog::architecture_geometry,
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
        ResultContext,
    },
    kits::{
        images::support::transform::{
            ImageCropMode,
            ImageEvalTransformConfig,
            ImageInterpolation,
        },
        support::interop::json_mirror_from_path,
    },
};

/// The name the timm tier's shared contracts are gathered under, beside the
/// kits'.
pub const TIMM_KIT: &str = "timm";

/// What every timm image classifier's loader reads beside its weights, as an
/// abstract build-catalog contract, `timm-classifier`: a hub repo's
/// `config.json` (`config`), the class `labels` and `label_names`, and the
/// `eval_transform`. Each classifier kit's contract extends it (`$base`)
/// with its checkpoint and geometry. Gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const TIMM_CLASSIFIER_CONTRACT: &str = include_str!("contract.yml");

/// The timm classifiers' shared contract, by its name in the built-in
/// catalog's `$contracts`.
pub const TIMM_CLASSIFIER_CATALOG_CONTRACT: &str = "timm-classifier";

/// A timm hub repo's `config.json`, as timm's `push_to_hf_hub` writes it.
///
/// Fields keep upstream's names. Fields the kits do not read are ignored.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct TimmModelConfigMirror {
    /// The registered architecture: `resnet50`, `vit_base_patch16_224`.
    pub architecture: String,

    /// The head's class count; 0 for a headless model.
    pub num_classes: usize,

    /// The pooled features' width.
    pub num_features: usize,

    /// The head's pooling, for the models that state it (`token`, `avg`).
    #[serde(default)]
    pub global_pool: Option<String>,

    /// The weights' published settings.
    pub pretrained_cfg: TimmPretrainedCfgMirror,
}

/// The `pretrained_cfg` of a timm `config.json`: the settings a weight set
/// was published with.
///
/// Fields keep upstream's names. Fields the kits do not read are ignored.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct TimmPretrainedCfgMirror {
    /// The weight set's tag: `a1_in1k`.
    #[serde(default)]
    pub tag: Option<String>,

    /// The eval input's `[channels, height, width]`.
    pub input_size: [usize; 3],

    /// A larger input the weights test better at, when there is one.
    #[serde(default)]
    pub test_input_size: Option<[usize; 3]>,

    /// Whether the model takes only `input_size`.
    #[serde(default)]
    pub fixed_input_size: bool,

    /// The resize filter's name: `bicubic`.
    #[serde(default = "default_interpolation")]
    pub interpolation: String,

    /// The fraction of the scale size the crop keeps.
    #[serde(default = "default_crop_pct")]
    pub crop_pct: f64,

    /// The crop at `test_input_size`, when there is one.
    #[serde(default)]
    pub test_crop_pct: Option<f64>,

    /// How the image is fitted: `center`, `squash` or `border`.
    #[serde(default = "default_crop_mode")]
    pub crop_mode: String,

    /// The normalisation mean, per channel.
    pub mean: Vec<f32>,

    /// The normalisation standard deviation, per channel.
    pub std: Vec<f32>,

    /// The head's class count the weights were trained for.
    #[serde(default)]
    pub num_classes: Option<usize>,

    /// The weights' license, when stated: `apache-2.0`.
    #[serde(default)]
    pub license: Option<String>,

    /// Where the weights come from.
    #[serde(default)]
    pub origin_url: Option<String>,
}

/// timm's `resolve_data_config` fallback filter.
fn default_interpolation() -> String {
    "bicubic".to_string()
}

/// timm's `DEFAULT_CROP_PCT`.
fn default_crop_pct() -> f64 {
    0.875
}

/// timm's `DEFAULT_CROP_MODE`.
fn default_crop_mode() -> String {
    "center".to_string()
}

impl TimmPretrainedCfgMirror {
    /// The eval transform the weights were published with, at their
    /// `input_size` and `crop_pct` (timm's default; the test size is not
    /// used).
    ///
    /// # Errors
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
    /// filter or crop mode that is not timm's eval set (`random`, …);
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), blamed
    /// on the [`Resource`](BunsenBlame::Resource) the settings were read from,
    /// for settings that do not validate
    /// ([`ImageEvalTransformConfig::try_validate`]).
    pub fn eval_transform_config(&self) -> BunsenResult<ImageEvalTransformConfig> {
        let interpolation =
            ImageInterpolation::from_timm_name(&self.interpolation).ok_or_else(|| {
                BunsenError::unsupported(format!(
                    "timm's {:?} interpolation in an eval transform",
                    self.interpolation
                ))
            })?;
        let crop_mode = match self.crop_mode.as_str() {
            "center" => ImageCropMode::Center,
            "squash" => ImageCropMode::Squash,
            "border" => ImageCropMode::Border,
            other => {
                return Err(BunsenError::unsupported(format!(
                    "timm's {other:?} crop mode"
                )));
            }
        };
        let [channels, height, width] = self.input_size;
        let transform = ImageEvalTransformConfig::new()
            .with_channels(channels)
            .with_size([height, width])
            .with_interpolation(interpolation)
            .with_crop_pct(self.crop_pct)
            .with_crop_mode(crop_mode)
            .with_mean(self.mean.clone())
            .with_std(self.std.clone());
        transform
            .try_validate()
            .blame_passed(BunsenBlame::Resource)
            .context("timm's pretrained_cfg")?;
        Ok(transform)
    }
}

/// A timm `config.json`'s text as its mirror.
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) for
/// text that is not a timm `config.json`.
pub fn timm_model_config_from_str(text: &str) -> BunsenResult<TimmModelConfigMirror> {
    serde_json::from_str(text).or_category(BunsenErrorCategory::Malformed, "a timm config.json")
}

/// A timm `config.json` file as its mirror.
///
/// # Errors
/// The `io::Error` of a file that cannot be read; a
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) for
/// one that is not a timm `config.json`.
pub fn timm_model_config_from_path(path: &Path) -> BunsenResult<TimmModelConfigMirror> {
    json_mirror_from_path(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::testing::ErrorMatcher;

    /// `timm/resnet50.a1_in1k`'s `config.json`, as the hub serves it.
    const RESNET50_A1: &str = r#"{
      "architecture": "resnet50",
      "num_classes": 1000,
      "num_features": 2048,
      "pretrained_cfg": {
        "tag": "a1_in1k",
        "custom_load": false,
        "input_size": [3, 224, 224],
        "test_input_size": [3, 288, 288],
        "fixed_input_size": false,
        "interpolation": "bicubic",
        "crop_pct": 0.95,
        "test_crop_pct": 1.0,
        "crop_mode": "center",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "num_classes": 1000,
        "pool_size": [7, 7],
        "first_conv": "conv1",
        "classifier": "fc",
        "origin_url": "https://github.com/huggingface/pytorch-image-models",
        "paper_ids": "arXiv:2110.00476"
      }
    }"#;

    /// A timm `config.json` reads: its architecture, class count, tag and
    /// test input size.
    #[test]
    fn test_a_timm_config_reads() {
        let config = timm_model_config_from_str(RESNET50_A1).unwrap();
        assert_eq!(config.architecture, "resnet50");
        assert_eq!(config.num_classes, 1000);
        assert_eq!(config.pretrained_cfg.tag.as_deref(), Some("a1_in1k"));
        assert_eq!(config.pretrained_cfg.test_input_size, Some([3, 288, 288]));
    }

    /// A timm `pretrained_cfg` converts to the eval transform of its crop and
    /// interpolation.
    #[test]
    fn test_a_timm_config_converts_to_its_eval_transform() {
        let config = timm_model_config_from_str(RESNET50_A1).unwrap();
        assert_eq!(
            config.pretrained_cfg.eval_transform_config().unwrap(),
            ImageEvalTransformConfig::new()
                .with_crop_pct(0.95)
                .with_interpolation(ImageInterpolation::Bicubic)
        );
    }

    /// A setting the transform refuses is not the code's fault: a
    /// `Constraint` whose blame passes to the file the settings were read
    /// from, under a frame naming timm's `pretrained_cfg`, the broken rule its
    /// cause.
    #[test]
    fn test_eval_transform_config_refuses_a_bad_setting() {
        let mut config = timm_model_config_from_str(RESNET50_A1).unwrap();
        config.pretrained_cfg.crop_pct = 0.0;
        ErrorMatcher::constraint()
            .blame(BunsenBlame::Resource)
            .frame_contains("timm's pretrained_cfg")
            .constraint_on("ImageEvalTransformConfig", "crop_pct")
            .assert_err(&config.pretrained_cfg.eval_transform_config());
    }

    /// A training-time interpolation (`random`) is no eval filter:
    /// `Unsupported`.
    #[test]
    fn test_eval_transform_config_refuses_a_training_filter() {
        let mut config = timm_model_config_from_str(RESNET50_A1).unwrap();
        config.pretrained_cfg.interpolation = "random".into();
        ErrorMatcher::unsupported()
            .message_contains("\"random\" interpolation")
            .assert_err(&config.pretrained_cfg.eval_transform_config());
    }

    /// A `config.json` that is not timm's is a `Malformed`.
    #[test]
    fn test_a_non_timm_file_is_an_invalid_resource() {
        ErrorMatcher::malformed()
            .message_contains("timm config.json")
            .assert_err(&timm_model_config_from_str("{\"model_type\": \"bert\"}"));
    }

    /// `timm-classifier` holds the slots every timm classifier's loader
    /// reads beside its checkpoint and geometry, by the card's names; each
    /// kit's contract extends it.
    #[cfg(feature = "store")]
    #[test]
    fn test_the_timm_classifier_contract() {
        use crate::{
            data::builds::CONFIG,
            kits::{
                images::{
                    classification::beit::pretrained::BEIT_CONTRACT,
                    support::card::{
                        EVAL_TRANSFORM,
                        LABEL_NAMES,
                        LABELS,
                    },
                },
                support::pretrained::catalog_contracts::testing::assert_contract_slots,
            },
        };
        assert_contract_slots(
            TIMM_CLASSIFIER_CONTRACT,
            TIMM_CLASSIFIER_CATALOG_CONTRACT,
            &[
                "abstract".to_string(),
                format!("{CONFIG}? [json]"),
                format!("{LABEL_NAMES}? [synset-lemmas]"),
                format!("{LABELS}? [synsets]"),
                format!("{EVAL_TRANSFORM}?: \"$object\""),
            ],
        );
        assert_contract_slots(
            BEIT_CONTRACT,
            "beit-classifier",
            &[
                "checkpoint [safetensors, pytorch]".to_string(),
                format!("{CONFIG}? [json]"),
                format!("{LABEL_NAMES}? [synset-lemmas]"),
                format!("{LABELS}? [synsets]"),
                format!("{EVAL_TRANSFORM}?: \"$object\""),
                "geometry?: \"geometry\"".to_string(),
            ],
        );
    }
}

/// The geometry of `config`'s architecture, as its template class in the
/// process catalog states it, among `contract`'s
/// ([`architecture_geometry`]):
/// what a kit builds a timm checkpoint whose build states no geometry from,
/// before its `config.json`'s per-weights settings.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported), naming the
/// contract's architectures, for one it has no class of.
pub fn timm_architecture<C: serde::de::DeserializeOwned>(
    config: &TimmModelConfigMirror,
    contract: &str,
) -> BunsenResult<C> {
    let architecture = config.architecture.as_str();
    architecture_geometry(contract, architecture).map_err(|e| match e.category() {
        BunsenErrorCategory::Unsupported => {
            let message = format!("timm's {}", e.message());
            e.with_message(message)
        }
        _ => e,
    })
}

/// `config`'s global pool, as a conv net pools: `None` when it names none.
///
/// # Errors
/// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a pool
/// the conv nets don't build.
pub fn timm_conv_global_pool(
    config: &TimmModelConfigMirror,
    kit: &str,
) -> BunsenResult<Option<GlobalPool2dConfig>> {
    config
        .global_pool
        .as_deref()
        .map(|pool| {
            GlobalPool2dConfig::from_timm(pool).ok_or_else(|| {
                BunsenError::unsupported(format!(
                    "timm's {} with a {pool:?} pool: the {kit} kit pools by avg, max, avgmax or \
                     catavgmax",
                    config.architecture
                ))
            })
        })
        .transpose()
}
