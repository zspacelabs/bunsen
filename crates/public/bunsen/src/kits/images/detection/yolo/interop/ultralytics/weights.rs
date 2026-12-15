//! Loading a released YOLO detector.

use alloc::{
    format,
    vec::Vec,
};

use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::{
        Device,
        TensorData,
    },
};

use super::{
    yolo_detector_head_layer,
    yolo_detector_rekey,
};
use crate::{
    blocks::images::models::dense_prediction::DensePredictionModel,
    burner::module::Rekey,
    data::{
        formats::LoadPolicy,
        resources::LoadedResourceSet,
    },
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
    },
    kits::images::{
        detection::yolo::YoloDetectorContractConfig,
        support::ultralytics::{
            UltralyticsYoloContract,
            interop::ultralytics_layer_prefix,
            load_ultralytics,
        },
    },
};

/// Checks a release file's bin table, the head's fixed `dfl` weight: the
/// values `0..bins`, as the decode assumes.
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) for a
/// table missing, of another size, or not `0..bins`.
fn check_bin_table(
    tensors: &[PackTensor],
    name: &str,
    bins: usize,
) -> BunsenResult<()> {
    let table = tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| BunsenError::malformed(format!("no bin table ({name})")))?;
    let bytes = table
        .to_bytes()
        .or_category_with(BunsenErrorCategory::Malformed, || {
            format!("the bin table {name}")
        })?;
    let values: Vec<f32> = TensorData::from_bytes(bytes, table.shape.clone(), table.dtype)
        .convert::<f32>()
        .try_into_vec::<f32>()
        .or_category_with(BunsenErrorCategory::Malformed, || {
            format!("the bin table {name}")
        })?;
    if values.len() != bins || values.iter().enumerate().any(|(i, v)| *v != i as f32) {
        return Err(BunsenError::malformed(format!(
            "the bin table {name} is {values:?}, not 0..{bins}"
        )));
    }
    Ok(())
}

/// A released YOLO detector's names, by [`yolo_detector_rekey`]; its
/// tensors checked first: the head's bin table is `0..bins`, as the decode
/// assumes (for more than one bin).
impl UltralyticsYoloContract for YoloDetectorContractConfig {
    fn try_ultralytics_rekey(&self) -> BunsenResult<Rekey> {
        yolo_detector_rekey(self)
    }

    /// The head's bin table, `0..bins`, for more than one bin.
    ///
    /// # Errors
    /// As [`yolo_detector_head_layer`], when the config does not lower;
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed)
    /// for a bin table that is not `0..bins`.
    fn try_check_ultralytics_tensors(
        &self,
        tensors: &[PackTensor],
    ) -> BunsenResult<()> {
        let head = yolo_detector_head_layer(self)?;
        // One bin (`YOLO26`'s direct distances): no table to check.
        if self.bins > 1 {
            check_bin_table(
                tensors,
                &format!("{}dfl.conv.weight", ultralytics_layer_prefix(head)),
                self.bins,
            )?;
        }
        Ok(())
    }
}

/// The model of `loaded`'s release file (its `checkpoint`), built from
/// `config`: the file's precision (float16), or wider as `policy` asks. The
/// kit's entry point over [`load_ultralytics`].
///
/// # Errors
/// As [`load_ultralytics`].
pub fn load_yolo_detector(
    loaded: &LoadedResourceSet,
    config: &YoloDetectorContractConfig,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<DensePredictionModel> {
    load_ultralytics(loaded, config, device, policy)
}
