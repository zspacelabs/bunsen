//! Loading a released YOLO detector.

use alloc::{
    format,
    vec::Vec,
};

use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::{
        DType,
        TensorData,
    },
};

use super::{
    yolo_detector_head_layer,
    yolo_detector_rekey,
};
use crate::{
    blocks::images::models::dense_prediction::DensePredictionModel,
    data::formats::NamedTensorsApplied,
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::images::{
        detection::yolo::YoloDetectorContractConfig,
        support::ultralytics::interop::ultralytics_layer_prefix,
    },
};

/// Checks a release file's bin table, the head's fixed `dfl` weight: the
/// values `0..bins`, as the decode assumes.
///
/// # Errors
/// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource) for a
/// table missing, of another size, or not `0..bins`.
fn check_bin_table(
    tensors: &[PackTensor],
    name: &str,
    bins: usize,
) -> BunsenResult<()> {
    let table = tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| BunsenError::invalid_resource(format!("no bin table ({name})")))?;
    let bytes = table
        .to_bytes()
        .map_err(|e| BunsenError::invalid_resource(format!("the bin table {name}: {e:?}")))?;
    let values: Vec<f32> = TensorData::from_bytes(bytes, table.shape.clone(), table.dtype)
        .convert::<f32>()
        .try_into_vec::<f32>()
        .map_err(|e| BunsenError::invalid_resource(format!("the bin table {name}: {e:?}")))?;
    if values.len() != bins || values.iter().enumerate().any(|(i, v)| *v != i as f32) {
        return Err(BunsenError::invalid_resource(format!(
            "the bin table {name} is {values:?}, not 0..{bins}"
        )));
    }
    Ok(())
}

/// Loads tensors named as a released YOLO detector's state dict into
/// `model`, built from `config`: the head's bin table checked to be
/// `0..bins` (for more than one bin), then [`Rekey::apply_as`](crate::burner::module::Rekey::apply_as)
/// under [`yolo_detector_rekey`]. Each floating tensor is cast to
/// `float_dtype`, or keeps the dtype it is stored in when `None`.
///
/// # Errors
/// As [`yolo_detector_rekey`], when `config` does not lower;
/// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource) for a
/// bin table that is not `0..bins`; as
/// [`Rekey::apply_as`](crate::burner::module::Rekey::apply_as), when the
/// checkpoint does not load into the model.
pub fn load_yolo_detector_tensors(
    model: &mut DensePredictionModel,
    config: &YoloDetectorContractConfig,
    tensors: impl IntoIterator<Item = PackTensor>,
    float_dtype: Option<DType>,
) -> BunsenResult<NamedTensorsApplied> {
    let tensors: Vec<PackTensor> = tensors.into_iter().collect();
    let head = yolo_detector_head_layer(config)?;
    // One bin (`YOLO26`'s direct distances): no table to check.
    if config.bins > 1 {
        check_bin_table(
            &tensors,
            &format!("{}dfl.conv.weight", ultralytics_layer_prefix(head)),
            config.bins,
        )?;
    }
    yolo_detector_rekey(config)?.apply_as(model, tensors, float_dtype)
}

/// The model of `loaded`'s release file (its `checkpoint`), built from
/// `config`: the file's precision (float16), or wider as `policy` asks.
///
/// # Errors
/// As [`load_ultralytics_placed`](crate::kits::images::support::ultralytics::interop::load_ultralytics_placed)
/// and [`load_yolo_detector_tensors`].
#[cfg(feature = "cache")]
pub fn load_yolo_detector(
    loaded: &crate::data::resources::LoadedResourceSet,
    config: &YoloDetectorContractConfig,
    device: &burn::tensor::Device,
    policy: crate::data::formats::LoadPolicy,
) -> BunsenResult<DensePredictionModel> {
    crate::kits::images::support::ultralytics::interop::load_ultralytics_placed(
        loaded,
        crate::data::builds::CHECKPOINT,
        config,
        device,
        policy,
        |model, tensors| load_yolo_detector_tensors(model, config, tensors, None),
    )
}
