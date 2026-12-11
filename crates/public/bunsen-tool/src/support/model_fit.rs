//! What a model a command chooses must fit: its device's memory.

use std::{
    collections::BTreeMap,
    rc::Rc,
};

use bunsen::{
    burner::device::device_memory_bytes,
    data::{
        catalog::{
            CatalogErrorExt,
            CatalogName,
            ResolvedBuild,
            select::{
                choose::{
                    OriginStage,
                    SelectRequest,
                    SelectionContext,
                },
                query::LabeledStage,
                state::{
                    DeriveTags,
                    DerivedKey,
                    SelectBuild,
                    SelectEnv,
                    SelectRun,
                },
            },
        },
        formats::LoadPolicy,
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
};
use bunsen_app::{
    device::BackendArgs,
    precision::MinPrecisionArgs,
};
use burn::tensor::{
    Device,
    FloatDType,
};
use serde_json::{
    Value,
    json,
};

/// The share of a device's memory a model a command chooses may take: the
/// rest is the KV cache's, the activations' and the runtime's.
pub const FIT_FRACTION: f64 = 0.75;

/// The label of the stage that keeps the builds that fit
/// ([`ModelFit::stage`]); `--unset fits` drops it.
pub const FITS: &str = "fits";

/// The derived tag of a build's gigabytes on the device
/// ([`ModelFit::device_gigabytes`]).
pub const DEVICE_GIGABYTES: &str = "device_gigabytes";

/// The device a command's choice loads on: how much it holds, and whether a
/// half-precision checkpoint loads on it widened to f32.
///
/// A command that chooses among builds the user did not name one by one
/// keeps only those whose weights fit [`FIT_FRACTION`] of it
/// ([`stage`](Self::stage)): a request for "a thinking Qwen3" does not
/// choose a 61 GB mixture of experts for a 24 GB card. A build named alone
/// is loaded whatever its size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelFit {
    /// The device's memory, in bytes ([`device_memory_bytes`]).
    pub device_bytes: u64,

    /// Whether a half-precision (`bf16`, `f16`) checkpoint loads in f32:
    /// what the load policy resolves on the device (wgpu has no `bf16`).
    pub widens_half: bool,
}

impl ModelFit {
    /// The fit of `device`, loading under `policy`; `None` where the device
    /// reports no memory.
    pub fn for_device(
        device: &Device,
        policy: LoadPolicy,
    ) -> Option<Self> {
        Some(ModelFit {
            device_bytes: device_memory_bytes(device)?,
            widens_half: policy
                .resolve(FloatDType::BF16, device, |_| true)
                .map_or(true, |dtype| dtype != FloatDType::BF16),
        })
    }

    /// The fit of the device `backend` selects, loading under `policy`, for
    /// a command that chooses before it loads anything (`--model list`,
    /// `fetch`): the device is opened only to read its memory.
    ///
    /// # Errors
    /// As [`BackendArgs::open`].
    pub fn open(
        backend: &BackendArgs,
        policy: LoadPolicy,
    ) -> BunsenResult<Option<Self>> {
        let device = backend.open()?;
        Ok(Self::for_device(&device, policy))
    }

    /// The most gigabytes a build may take on the device:
    /// [`FIT_FRACTION`] of its memory, to a tenth.
    pub fn budget_gigabytes(&self) -> f64 {
        (FIT_FRACTION * self.device_bytes as f64 / 1e9 * 10.0).floor() / 10.0
    }

    /// `build`'s gigabytes on the device: its files' bytes, doubled for a
    /// half-precision checkpoint that loads widened; `0` when its size is
    /// unknown, which every budget admits.
    pub fn device_gigabytes(
        &self,
        build: &ResolvedBuild,
    ) -> f64 {
        let resources = build.resource_set();
        let Some(bytes) = resources.size() else {
            return 0.0;
        };
        let half = resources
            .dtypes()
            .iter()
            .any(|d| matches!(*d, "bfloat16" | "float16" | "bf16" | "f16"));
        let growth = if half && self.widens_half { 2.0 } else { 1.0 };
        bytes as f64 * growth / 1e9
    }

    /// Refuses `build` when it does not fit: its
    /// [`device_gigabytes`](Self::device_gigabytes) over the
    /// [`budget_gigabytes`](Self::budget_gigabytes). Asked of the build a
    /// command chose, named or not, before anything is fetched.
    ///
    /// # Errors
    /// [`Policy`](bunsen::errors::BunsenErrorKind::Policy), naming the build,
    /// its size on the device, the budget, and `--ignore-fit`.
    pub fn check(
        &self,
        build: &ResolvedBuild,
    ) -> BunsenResult<()> {
        let needs = self.device_gigabytes(build);
        let budget = self.budget_gigabytes();
        if needs <= budget {
            return Ok(());
        }
        Err(BunsenError::policy(format!(
            "{} takes {needs:.1} GB on this device, over the {budget:.1} GB a model may take \
             (three quarters of its {:.1} GB); --ignore-fit chooses it anyway",
            build.name,
            self.device_bytes as f64 / 1e9
        )))
    }

    /// The stage that keeps the builds that fit:
    /// `{keep: {$device_gigabytes: {le: B}}, as: fits}`.
    pub fn stage(&self) -> LabeledStage {
        serde_saphyr::from_str(&format!(
            "{{keep: {{${DEVICE_GIGABYTES}: {{le: {}}}}}, as: {FITS}}}",
            self.budget_gigabytes()
        ))
        .expect("the fit stage parses")
    }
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
    /// `policy`, opened only to read its memory ([`ModelFit::open`]); `None`
    /// with `--ignore-fit`, which opens nothing.
    ///
    /// # Errors
    /// As [`ModelFit::open`].
    pub fn open_fit(
        &self,
        backend: &BackendArgs,
        policy: LoadPolicy,
    ) -> BunsenResult<Option<ModelFit>> {
        if self.ignore_fit {
            Ok(None)
        } else {
            ModelFit::open(backend, policy)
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
    /// What the chosen model must fit ([`ModelFit::open`]); `None` with
    /// `--ignore-fit`.
    ///
    /// # Errors
    /// As [`ModelFit::open`].
    pub fn fit(&self) -> BunsenResult<Option<ModelFit>> {
        self.ignore
            .open_fit(&self.device, self.precision.load_policy())
    }
}

/// The one build `request` (with `prefix` first) chooses among `universe`,
/// as [`SelectionContext::choose`] does; when none is left and `fit`'s
/// [`FITS`] stage removed some, the error says so: the budget, and
/// `--ignore-fit`.
///
/// # Errors
/// [`Policy`](bunsen::errors::BunsenErrorKind::Policy): the context's
/// errors ([`SelectionContext::compose`],
/// [`SelectionContext::run_composed`]), and an empty choice
/// ([`SelectRun::empty_error`]), as above.
pub fn choose_fitting(
    context: &SelectionContext,
    env: &SelectEnv<'_>,
    universe: &[CatalogName],
    prefix: Option<OriginStage>,
    request: &SelectRequest,
    fit: Option<&ModelFit>,
) -> BunsenResult<(Rc<SelectBuild>, SelectRun)> {
    let policy = |e: BunsenError| BunsenError::policy(e.problem_message());
    let composed = context
        .compose(env, prefix, request, true)
        .map_err(policy)?;
    let run = context
        .run_composed(env, Some(universe), &composed)
        .map_err(policy)?;
    let Some(first) = run.table.rows.first() else {
        let mut message = run.empty_error().problem_message();
        if let Some(fit) = fit
            && run.dropped_by(FITS) > 0
        {
            message.push_str(&format!(
                "; `{FITS}` keeps the builds within {:.1} GB, three quarters of this device's \
                 memory; --ignore-fit chooses past it",
                fit.budget_gigabytes()
            ));
        }
        return Err(BunsenError::policy(message));
    };
    let chosen = env.build(&first.entry.path).map_err(policy)?;
    Ok((chosen, run))
}

/// The derive step that writes each build's [`DEVICE_GIGABYTES`].
pub struct DeviceSizeTags(pub ModelFit);

impl DeriveTags for DeviceSizeTags {
    fn keys(&self) -> Vec<DerivedKey> {
        vec![DerivedKey {
            name: DEVICE_GIGABYTES.to_string(),
            description:
                "The build's gigabytes on the device it loads on: its files', doubled for a \
                          half-precision checkpoint loaded in f32."
                    .to_string(),
        }]
    }

    fn tags(
        &self,
        build: &ResolvedBuild,
    ) -> BTreeMap<String, Value> {
        BTreeMap::from([(
            DEVICE_GIGABYTES.to_string(),
            json!(self.0.device_gigabytes(build)),
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::testing::card_24gb;

    /// An accelerator that reports its memory does in a build with its
    /// feature, which turns on bunsen's (where the read is compiled).
    #[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
    #[test]
    fn test_an_accelerator_reports_its_memory() {
        let fit = ModelFit::open(&BackendArgs::default(), LoadPolicy::performance())
            .unwrap()
            .expect("the device's memory");
        assert!(fit.device_bytes > 0, "{fit:?}");
    }

    /// The budget is three quarters of the device, to a tenth of a gigabyte;
    /// the stage reads it.
    #[test]
    fn test_budget_and_stage() {
        let fit = card_24gb();
        assert_eq!(fit.budget_gigabytes(), 18.0);
        let stage = serde_json::to_string(&fit.stage()).unwrap();
        assert!(
            stage.contains("device_gigabytes") && stage.contains("18"),
            "{stage}"
        );
        assert!(stage.contains(FITS), "{stage}");
    }
}
