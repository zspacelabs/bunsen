//! Reading a release file, and loading one into a YOLO kit's model.

use alloc::{
    format,
    vec::Vec,
};
use std::path::Path;

use burn::{
    store::burn_pack::Tensor as PackTensor,
    tensor::{
        DType,
        Device,
        FloatDType,
    },
};

use crate::{
    data::{
        builds::CHECKPOINT,
        formats::{
            LoadPolicy,
            NamedTensorsApplied,
            read_pytorch_tensors_under,
        },
        resources::LoadedResourceSet,
    },
    errors::{
        BunsenResult,
        ResultContext,
    },
    kits::{
        images::support::ultralytics::UltralyticsYoloContract,
        support::interop::load_tensors_placed,
    },
};

/// The pickle key a release file keeps its model under.
pub const ULTRALYTICS_MODEL_KEY: &str = "model";

/// Every tensor of the release file at `path`: the state dict of the module
/// pickled under its `model`, as stored (float16, and `int64` batch-norm
/// counters), under the checkpoint's names. The rest of the pickle (its
/// training state and metadata) is not read, and the package that wrote it
/// is not needed.
///
/// # Errors
/// As [`read_pytorch_tensors_under`]: a missing file is a
/// [`Lookup`](crate::errors::BunsenErrorKind::Lookup), a file with no
/// `model` an [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource).
pub fn read_ultralytics_tensors(path: &Path) -> BunsenResult<Vec<PackTensor>> {
    read_pytorch_tensors_under(path, ULTRALYTICS_MODEL_KEY)
}

/// Loads tensors named as a `C` release file's state dict into `model`,
/// built from `config`: the tensors checked
/// ([`UltralyticsYoloContract::try_check_ultralytics_tensors`]), then
/// [`Rekey::apply_as`](crate::burner::module::Rekey::apply_as) under the config's
/// [`try_ultralytics_rekey`](UltralyticsYoloContract::try_ultralytics_rekey).
/// Each floating tensor is cast to `float_dtype`, or keeps the dtype it is
/// stored in when `None`.
///
/// # Errors
/// As [`UltralyticsYoloContract::try_ultralytics_rekey`], when `config`
/// does not lower; as
/// [`UltralyticsYoloContract::try_check_ultralytics_tensors`], for tensors
/// the model cannot take; as [`Rekey::apply_as`](crate::burner::module::Rekey::apply_as), when the checkpoint does
/// not load into the model.
pub fn load_ultralytics_tensors<C: UltralyticsYoloContract>(
    model: &mut C::Model,
    config: &C,
    tensors: impl IntoIterator<Item = PackTensor>,
    float_dtype: Option<FloatDType>,
) -> BunsenResult<NamedTensorsApplied> {
    let tensors: Vec<PackTensor> = tensors.into_iter().collect();
    config.try_check_ultralytics_tensors(&tensors)?;
    config
        .try_ultralytics_rekey()?
        .apply_as(model, tensors, float_dtype.map(DType::from))
}

/// The `C` model of `loaded`'s release file (its [`CHECKPOINT`]), built
/// from `config` and loaded by [`load_ultralytics_tensors`] at the
/// precision the file stores (float16), then placed by `policy`
/// ([`load_tensors_placed`]).
///
/// # Errors
/// As [`read_ultralytics_tensors`], under a frame naming the file; then as
/// [`load_tensors_placed`] and [`load_ultralytics_tensors`].
pub fn load_ultralytics<C: UltralyticsYoloContract>(
    loaded: &LoadedResourceSet,
    config: &C,
    device: &Device,
    policy: LoadPolicy,
) -> BunsenResult<C::Model> {
    let tensors = read_ultralytics_tensors(loaded.expect(CHECKPOINT)?)
        .with_context(|| format!("reading {}'s {CHECKPOINT}", loaded.map.name))?;
    load_tensors_placed(
        tensors,
        || format!("loading {}'s {CHECKPOINT}", loaded.map.name),
        config,
        device,
        policy,
        |model, tensors| load_ultralytics_tensors(model, config, tensors, None),
    )
}
