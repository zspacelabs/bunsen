//! [`IgnoreFitArgs`] and [`ModelFitArgs`]: the device a choice is held to.

use bunsen::{
    data::{
        catalog::select::menu::ModelFit,
        formats::LoadPolicy,
    },
    errors::BunsenResult,
};
use burn::tensor::Device;

use crate::{
    device::BackendArgs,
    precision::MinPrecisionArgs,
};

/// The fit of the device `backend` selects, loading under `policy`, for a
/// command that chooses before it loads anything (`--model list`, `fetch`):
/// the device is built only to read its memory, and its runtime is not
/// started where its backend cannot report it ([`ModelFit::for_device`]).
/// Reading memory queues no work, so no
/// [`DeviceSession`](bunsen::burner::device::DeviceSession) waits on the
/// device: waiting would start the runtime the read skipped.
///
/// # Errors
/// As [`BackendArgs::try_init`].
pub fn open_model_fit(
    backend: &BackendArgs,
    policy: LoadPolicy,
) -> BunsenResult<Option<ModelFit>> {
    let device = backend.try_init()?;
    Ok(ModelFit::for_device(&device, policy))
}

/// `--ignore-fit`, for `#[command(flatten)]`: whether a chosen model is held
/// to the device's memory.
#[derive(clap::Args, Debug, Clone, Copy, Default)]
pub struct IgnoreFitArgs {
    /// Choose a model whatever its size.
    ///
    /// No `fits` stage, and no refusal of a build larger than three quarters
    /// of the device's memory; the device is not opened to read it.
    #[arg(long)]
    pub ignore_fit: bool,
}

impl IgnoreFitArgs {
    /// What a model must fit on `device`, loading under `policy`
    /// ([`ModelFit::for_device`]); `None` with `--ignore-fit`.
    pub fn fit(
        &self,
        device: &Device,
        policy: LoadPolicy,
    ) -> Option<ModelFit> {
        if self.ignore_fit {
            None
        } else {
            ModelFit::for_device(device, policy)
        }
    }

    /// What a model must fit on the device `backend` selects, loading under
    /// `policy`, opened only to read its memory ([`open_model_fit`]); `None`
    /// with `--ignore-fit`, which opens nothing.
    ///
    /// # Errors
    /// As [`open_model_fit`].
    pub fn open_fit(
        &self,
        backend: &BackendArgs,
        policy: LoadPolicy,
    ) -> BunsenResult<Option<ModelFit>> {
        if self.ignore_fit {
            Ok(None)
        } else {
            open_model_fit(backend, policy)
        }
    }
}

/// The device a command that chooses a model without loading it (`fetch`)
/// holds its choice to, as the run it fetches for would: for
/// `#[command(flatten)]`.
#[derive(clap::Args, Debug, Clone, Default)]
pub struct ModelFitArgs {
    /// The device the model is for, as a run takes it: opened only to read
    /// its memory.
    #[clap(flatten)]
    pub device: BackendArgs,

    /// The narrowest float the weights would be placed in, as a run takes
    /// it: what they take on the device.
    #[clap(flatten)]
    pub precision: MinPrecisionArgs,

    /// `--ignore-fit`.
    #[clap(flatten)]
    pub ignore: IgnoreFitArgs,
}

impl ModelFitArgs {
    /// What the chosen model must fit ([`open_model_fit`]); `None` with
    /// `--ignore-fit`.
    ///
    /// # Errors
    /// As [`open_model_fit`].
    pub fn fit(&self) -> BunsenResult<Option<ModelFit>> {
        self.ignore
            .open_fit(&self.device, self.precision.load_policy())
    }
}

#[cfg(all(test, any(feature = "cuda", feature = "metal", feature = "vulkan")))]
mod tests {
    use super::*;

    /// An accelerator that reports its memory does in a build with its
    /// feature, which turns on bunsen's (where the read is compiled).
    #[test]
    fn test_an_accelerator_reports_its_memory() {
        let fit = open_model_fit(&BackendArgs::default(), LoadPolicy::performance())
            .unwrap()
            .expect("the device's memory");
        assert!(fit.device_bytes > 0, "{fit:?}");
    }
}
