//! A pretrained depth estimator by name.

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
        depth::yolo::pretrained::{
            YoloDepthEstimatorConstructConfig,
            default_yolo_depth_factory,
        },
        support::{
            card::ImageModelCard,
            dense::ImageDensePredictor,
        },
    },
};
use burn::tensor::Device;

/// The checkpoint `images depth` loads when none is named.
pub const DEFAULT_DEPTH_ESTIMATOR: &str = "ultralytics/yolo26n-depth";

/// A loaded depth estimator: the model and its card.
pub struct LoadedDepthEstimator {
    /// The model, as a dense predictor.
    pub model: Box<dyn ImageDensePredictor>,

    /// Its eval transform and depth data.
    pub card: ImageModelCard,
}

/// The depth estimation kits' factory: the YOLO depth estimators'.
///
/// # Errors
/// When the factory doesn't build.
pub fn depth_estimator_factory() -> BunsenResult<BuildFactory<YoloDepthEstimatorConstructConfig>> {
    default_yolo_depth_factory()
}

/// The depth estimators bunsen knows by name: each row's id and build, in
/// order.
///
/// # Errors
/// When the factory doesn't build, or a listed id doesn't look up.
pub fn depth_estimator_rows() -> BunsenResult<Vec<(String, ResolvedBuild)>> {
    let factory = depth_estimator_factory()?;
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
pub fn load_depth_estimator(
    name: &str,
    cache: &ResourceCache,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<LoadedDepthEstimator> {
    let construct = std::sync::Arc::unwrap_or_clone(
        depth_estimator_factory()?.load_construct(name, cache, device, policy)?,
    );
    Ok(LoadedDepthEstimator {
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
pub fn fetch_depth_estimator(
    name: &str,
    cache: &ResourceCache,
) -> BunsenResult<(String, LoadedResourceSet)> {
    let model = depth_estimator_factory()?.resolve(name, cache)?;
    let map = model.plan(cache)?;
    Ok((model.id().to_string(), cache.load(&map)?))
}
