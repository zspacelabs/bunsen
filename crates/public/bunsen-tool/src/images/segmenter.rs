//! A pretrained semantic segmenter by name.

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
        segmentation::yolo::pretrained::{
            YoloSemanticSegmenterConstructConfig,
            default_yolo_sem_factory,
        },
        support::{
            card::ImageModelCard,
            dense::ImageDensePredictor,
        },
    },
};
use burn::tensor::Device;

/// The checkpoint `images segment` loads when none is named.
pub const DEFAULT_SEGMENTER: &str = "ultralytics/yolo26n-sem";

/// A loaded semantic segmenter: the model and its card.
pub struct LoadedSegmenter {
    /// The model, as a dense predictor.
    pub model: Box<dyn ImageDensePredictor>,

    /// Its eval transform, labels and segmentation data.
    pub card: ImageModelCard,
}

/// The semantic segmentation kits' factory: the YOLO semantic segmenters'.
///
/// # Errors
/// When the factory doesn't build.
pub fn segmenter_factory() -> BunsenResult<BuildFactory<YoloSemanticSegmenterConstructConfig>> {
    default_yolo_sem_factory()
}

/// The semantic segmenters bunsen knows by name: each row's id and build, in
/// order.
///
/// # Errors
/// When the factory doesn't build, or a listed id doesn't look up.
pub fn segmenter_rows() -> BunsenResult<Vec<(String, ResolvedBuild)>> {
    let factory = segmenter_factory()?;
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
pub fn load_segmenter(
    name: &str,
    cache: &ResourceCache,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<LoadedSegmenter> {
    let construct = std::sync::Arc::unwrap_or_clone(
        segmenter_factory()?.load_construct(name, cache, device, policy)?,
    );
    Ok(LoadedSegmenter {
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
pub fn fetch_segmenter(
    name: &str,
    cache: &ResourceCache,
) -> BunsenResult<(String, LoadedResourceSet)> {
    let model = segmenter_factory()?.resolve(name, cache)?;
    let map = model.plan(cache)?;
    Ok((model.id().to_string(), cache.load(&map)?))
}
