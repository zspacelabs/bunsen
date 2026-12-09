//! # Constructing a pretrained YOLO detector

use alloc::vec;

use burn::tensor::Device;

use crate::{
    blocks::images::models::dense_prediction::DensePredictionModel,
    data::{
        formats::LoadPolicy,
        resources::LoadedResourceSet,
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::images::{
        detection::yolo::{
            YOLO_BOX_SET,
            YOLO_CLASS_SET,
            YOLO_MASK_COEFFICIENT_SET,
            YOLO_ONE_TO_ONE_BOX_SET,
            YOLO_ONE_TO_ONE_CLASS_SET,
            YOLO_ONE_TO_ONE_MASK_COEFFICIENT_SET,
            YOLO_PROTOTYPE_SET,
            YOLO_SUPPRESSION_MODE,
            YOLO_TOP_K_MODE,
            YoloDetectorContractConfig,
            interop::ultralytics::load_yolo_detector,
            pretrained::{
                CHECKPOINT,
                YOLO_DET_KIT,
            },
        },
        support::{
            card::{
                DetectionMaskSets,
                ImageDetectionCard,
                ImageDetectionMode,
                ImageModelCard,
            },
            labels::ImageLabelSet,
            pretrained::{
                TimmConstructConfig,
                TimmImageContract,
            },
            timm::interop::TimmModelConfigMirror,
            ultralytics::{
                YoloGeneration,
                interop::read_ultralytics_class_names,
            },
        },
    },
    ops::images::boxes::{
        BoxDecodeConfig,
        BoxDistanceEncoding,
        BoxSelectionConfig,
        BoxSelectionMode,
    },
};

/// How a pretrained YOLO detector is built: the config the model is
/// initialised from before the release file is read into it.
///
/// The kit's [`ConstructInit`](crate::data::builds::ConstructInit) hook,
/// behind [`default_yolo_det_factory`](super::default_yolo_det_factory). It
/// builds a [`DensePredictionModel`] from the config, reads the release file
/// into it with [`load_yolo_detector`], and reads the build's
/// [`ImageModelCard`]: its eval transform, its labels (the class names the
/// release file carries) and its detection decode (the box and class sets, the
/// config's bins, and the reference's default selection).
///
/// The config comes from [`with_config`](Self::with_config), which wins;
/// else from the geometry the build states. Every row states one.
pub type YoloDetectorConstructConfig = TimmConstructConfig<YoloDetectorContractConfig>;

impl YoloDetectorContractConfig {
    /// The card's detection modes for this geometry, at the reference's
    /// prediction defaults (confidence 0.25, overlap 0.5, at most 1000
    /// detections):
    /// - `YOLOv8` and `YOLO11`: [`YOLO_SUPPRESSION_MODE`], the box and class
    ///   sets decoded from their bins, suppressed per class;
    /// - `YOLO26`: [`YOLO_TOP_K_MODE`] by default, the second copy's sets
    ///   (trained one-to-one) selected by top-k, its 1000 best pairs; then
    ///   [`YOLO_SUPPRESSION_MODE`] on the first copy. Both decode their
    ///   distances directly.
    ///
    /// A segmenter's modes make masks too: each from its own copy's
    /// mask-coefficient set over the [`YOLO_PROTOTYPE_SET`].
    pub fn detection_card(&self) -> ImageDetectionCard {
        let decode = BoxDecodeConfig::new(match self.bins {
            1 => BoxDistanceEncoding::Direct,
            bins => BoxDistanceEncoding::Binned(bins),
        });
        let masks = |coefficients: &str| {
            self.mask_coefficients.map(|_| DetectionMaskSets {
                coefficients: coefficients.into(),
                prototypes: YOLO_PROTOTYPE_SET.into(),
            })
        };
        let suppression = ImageDetectionMode {
            name: YOLO_SUPPRESSION_MODE.into(),
            box_set: YOLO_BOX_SET.into(),
            class_set: YOLO_CLASS_SET.into(),
            decode: decode.clone(),
            selection: BoxSelectionConfig::new(),
            masks: masks(YOLO_MASK_COEFFICIENT_SET),
        };
        match self.generation {
            YoloGeneration::V26 => ImageDetectionCard {
                modes: vec![
                    ImageDetectionMode {
                        name: YOLO_TOP_K_MODE.into(),
                        box_set: YOLO_ONE_TO_ONE_BOX_SET.into(),
                        class_set: YOLO_ONE_TO_ONE_CLASS_SET.into(),
                        decode,
                        selection: BoxSelectionConfig::new().with_mode(BoxSelectionMode::TopK),
                        masks: masks(YOLO_ONE_TO_ONE_MASK_COEFFICIENT_SET),
                    },
                    suppression,
                ],
            },
            _ => ImageDetectionCard::single(suppression),
        }
    }
}

impl TimmImageContract for YoloDetectorContractConfig {
    type Model = DensePredictionModel;

    const CONSTRUCT: &'static str = "YoloDetectorConstructConfig";
    const KIT: &'static str = YOLO_DET_KIT;

    fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// No timm hub repo holds a YOLO detector.
    ///
    /// # Errors
    /// Always [`Unsupported`](crate::errors::BunsenErrorKind::Unsupported).
    fn from_timm_config(config: &TimmModelConfigMirror) -> BunsenResult<Self> {
        Err(BunsenError::unsupported(format!(
            "the yolo kit reads no timm `config.json` (architecture `{}`): its rows state their \
             geometry",
            config.architecture
        )))
    }

    fn load(
        loaded: &LoadedResourceSet,
        config: &Self,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<DensePredictionModel> {
        load_yolo_detector(loaded, config, device, policy)
    }

    /// The detection decode, and the labels the release file carries (its
    /// model's class names), unless the build binds labels of its own.
    ///
    /// # Errors
    /// As [`read_ultralytics_class_names`], for a release file whose names
    /// do not read.
    fn finish_card(
        &self,
        card: ImageModelCard,
        loaded: &LoadedResourceSet,
    ) -> BunsenResult<ImageModelCard> {
        let card = card.with_detection(Some(self.detection_card()));
        if card.labels.is_some() {
            return Ok(card);
        }
        let names = read_ultralytics_class_names(loaded.expect(CHECKPOINT)?)?;
        Ok(card.with_labels(Some(ImageLabelSet::try_from_names(names)?)))
    }
}
