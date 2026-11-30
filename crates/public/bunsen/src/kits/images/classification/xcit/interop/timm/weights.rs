//! Loading a timm `XCiT` checkpoint.

use alloc::vec::Vec;

use burn::store::burn_pack::Tensor as PackTensor;

use super::xcit_rekey;
use crate::{
    blocks::transformers::models::vision_encoder::VisionEncoderModel,
    burner::module::CanonicalKeys,
    data::formats::{
        NamedTensorsApplied,
        split_rows,
    },
    errors::BunsenResult,
    kits::images::classification::vit::interop::timm::vit_row_splits,
};

/// Loads tensors named as timm's `Xcit` state dict into `model`: the layers'
/// fused `qkv` projections split by rows ([`vit_row_splits`]), then
/// [`Rekey::apply_to`](crate::burner::module::Rekey::apply_to) under
/// [`xcit_rekey`] and the model's canonical map.
///
/// # Errors
/// As [`split_rows`], and as
/// [`Rekey::apply_to`](crate::burner::module::Rekey::apply_to) when the
/// checkpoint does not load into the model.
pub fn load_xcit_tensors(
    model: &mut VisionEncoderModel,
    tensors: impl IntoIterator<Item = PackTensor>,
) -> BunsenResult<NamedTensorsApplied> {
    let tensors: Vec<PackTensor> = tensors.into_iter().collect();
    let tensors = split_rows(tensors, &vit_row_splits())?;
    xcit_rekey()
        .then(model.canonical_rekey())
        .apply_to(model, tensors)
}

/// The model of `loaded`'s timm checkpoint (its `checkpoint`), built from
/// `config`: the file's precision, or wider as `policy` asks.
///
/// # Errors
/// As [`ModuleInit::try_init`](crate::burner::module::ModuleInit::try_init)
/// of `config`; as
/// [`checkpoint_tensors`](crate::kits::support::interop::checkpoint_tensors)
/// reading the file; as [`load_xcit_tensors`], under a frame naming the
/// file; and as [`LoadPolicy::place`](crate::data::formats::LoadPolicy::place).
#[cfg(feature = "cache")]
pub fn load_xcit(
    loaded: &crate::data::resources::LoadedResourceSet,
    config: &crate::kits::images::classification::xcit::XcitContractConfig,
    device: &burn::tensor::Device,
    policy: crate::data::formats::LoadPolicy,
) -> BunsenResult<VisionEncoderModel> {
    use crate::{
        burner::module::ModuleInit,
        errors::ResultContext,
        kits::{
            images::classification::xcit::pretrained::CHECKPOINT,
            support::interop::checkpoint_tensors,
        },
    };
    let mut model: VisionEncoderModel = config.try_init(device)?;
    load_xcit_tensors(&mut model, checkpoint_tensors(loaded, CHECKPOINT)?)
        .with_context(|| format!("loading {}'s {CHECKPOINT}", loaded.map.name))?;
    policy.place(model, device, |_| true)
}
