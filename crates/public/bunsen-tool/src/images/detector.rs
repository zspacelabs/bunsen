//! A pretrained detector by name.

use bunsen::{
    data::{
        builds::BuildFactory,
        catalog::ResolvedBuild,
        formats::LoadPolicy,
        resources::{
            LoadedResourceSet,
            ResourceCache,
        },
    },
    errors::BunsenResult,
    kits::images::{
        detection::yolo::pretrained::{
            YoloDetectorConstructConfig,
            default_yolo_det_factory,
        },
        support::{
            card::ImageModelCard,
            dense::ImageDensePredictor,
        },
    },
};
use burn::tensor::Device;

/// The checkpoint `images detect` loads when none is named.
pub const DEFAULT_DETECTOR: &str = "ultralytics/yolov8n";

/// A loaded detector: the model and its card.
pub struct LoadedDetector {
    /// The model, as a dense predictor.
    pub model: Box<dyn ImageDensePredictor>,

    /// Its eval transform, labels and detection decode.
    pub card: ImageModelCard,
}

/// The detection kits' factory: the YOLO detectors'.
///
/// # Errors
/// When the factory doesn't build.
pub fn detector_factory() -> BunsenResult<BuildFactory<YoloDetectorConstructConfig>> {
    default_yolo_det_factory()
}

/// The detectors bunsen knows by name: each row's id and build, in order.
///
/// # Errors
/// When the factory doesn't build, or a listed id doesn't look up.
pub fn detector_rows() -> BunsenResult<Vec<(String, ResolvedBuild)>> {
    let factory = detector_factory()?;
    factory
        .ids()
        .into_iter()
        .map(|id| Ok((id.clone(), factory.lookup(&id)?.1)))
        .collect()
}

/// The checkpoint `name`, loaded on `device` under `policy`.
///
/// # Errors
/// When the factory doesn't build; as
/// [`BuildFactory::load_construct`].
pub fn load_detector(
    name: &str,
    cache: &ResourceCache,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<LoadedDetector> {
    let construct = std::sync::Arc::unwrap_or_clone(
        detector_factory()?.load_construct(name, cache, device, policy)?,
    );
    Ok(LoadedDetector {
        model: Box::new(construct.model),
        card: construct.card,
    })
}

/// The checkpoint `name`'s files, fetched into `cache`: its id, and the
/// loaded set.
///
/// # Errors
/// When the factory doesn't build; as resolving, planning and loading the
/// build.
pub fn fetch_detector(
    name: &str,
    cache: &ResourceCache,
) -> BunsenResult<(String, LoadedResourceSet)> {
    let model = detector_factory()?.resolve(name, cache)?;
    let map = model.plan(cache)?;
    Ok((model.id().to_string(), cache.load(&map)?))
}
