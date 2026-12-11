//! A pretrained dense predictor by name, whatever its task's kit.

use bunsen::{
    data::{
        formats::LoadPolicy,
        resources::ResourceCache,
    },
    errors::BunsenResult,
    kits::images::support::{
        card::ImageModelCard,
        dense::ImageDensePredictor,
        pretrained::dense_kit_for,
    },
};
use burn::tensor::Device;

use crate::images::ImageTask;

/// A loaded dense predictor: the model and its card.
pub struct LoadedDenseModel {
    /// The model, as any kit's dense predictor.
    pub model: Box<dyn ImageDensePredictor>,

    /// Its eval transform, labels, and its task's decode.
    pub card: ImageModelCard,
}

/// The checkpoint `name` of `task`, loaded on `device` under `policy`
/// through the kit it loads through ([`dense_kit_for`]).
///
/// # Errors
/// As [`ImageTask::dense_kits`] and the kit's
/// [`load`](bunsen::kits::images::support::pretrained::DensePredictorKitFactory::load).
pub fn load_dense_model(
    task: ImageTask,
    name: &str,
    cache: &ResourceCache,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<LoadedDenseModel> {
    let kits = task.dense_kits()?;
    let (model, card) = dense_kit_for(&kits, name).load(name, cache, device, policy)?;
    Ok(LoadedDenseModel { model, card })
}
