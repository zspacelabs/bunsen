//! Reading a release file.

use alloc::{
    format,
    vec::Vec,
};
use std::path::Path;

use burn::store::burn_pack::Tensor as PackTensor;

use crate::{
    data::formats::read_pytorch_tensors_under,
    errors::BunsenResult,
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

/// The model of `loaded`'s release file under `key`, built from `config`,
/// loaded by `apply` (the kit's `load_{target}_tensors`) at the precision
/// the file stores, then placed by `policy`
/// ([`load_tensors_placed`](crate::kits::support::interop::load_tensors_placed)).
///
/// # Errors
/// As [`read_ultralytics_tensors`], under a frame naming the file; then as
/// [`load_tensors_placed`](crate::kits::support::interop::load_tensors_placed).
#[cfg(feature = "cache")]
pub fn load_ultralytics_placed<C, M>(
    loaded: &crate::data::resources::LoadedResourceSet,
    key: &str,
    config: &C,
    device: &burn::tensor::Device,
    policy: crate::data::formats::LoadPolicy,
    apply: impl FnOnce(
        &mut M,
        Vec<PackTensor>,
    ) -> BunsenResult<crate::data::formats::NamedTensorsApplied>,
) -> BunsenResult<M>
where
    C: crate::burner::module::ModuleInit<M>,
    M: burn::module::Module,
{
    use crate::errors::ResultContext;

    let tensors = read_ultralytics_tensors(loaded.expect(key)?)
        .with_context(|| format!("reading {}'s {key}", loaded.map.name))?;
    crate::kits::support::interop::load_tensors_placed(
        tensors,
        || format!("loading {}'s {key}", loaded.map.name),
        config,
        device,
        policy,
        apply,
    )
}
