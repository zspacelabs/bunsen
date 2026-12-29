//! What a model a command chooses must fit: its device's memory.

use alloc::{
    collections::BTreeMap,
    format,
    rc::Rc,
    string::{
        String,
        ToString,
    },
    vec,
    vec::Vec,
};

use burn::tensor::{
    Device,
    FloatDType,
};
use serde_json::{
    Value,
    json,
};

use crate::{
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
        BunsenBlame,
        BunsenError,
        BunsenResult,
    },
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
    /// reports no memory ([`device_memory_bytes`], which does not open a
    /// device whose backend cannot report it in this build).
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
        let growth = if resources.is_half_precision() && self.widens_half {
            2.0
        } else {
            1.0
        };
        bytes as f64 * growth / 1e9
    }

    /// Refuses `build` when it does not fit: its
    /// [`device_gigabytes`](Self::device_gigabytes) over the
    /// [`budget_gigabytes`](Self::budget_gigabytes). Asked of the build a
    /// command chose, named or not, before anything is fetched.
    ///
    /// # Errors
    /// [`Refused`](crate::errors::BunsenErrorCategory::Refused), naming the build,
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
        Err(BunsenError::refused(format!(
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

/// The one build `request` (with `prefix` first) chooses among `universe`,
/// as [`SelectionContext::choose`] does; when none is left and `fit`'s
/// [`FITS`] stage removed some, the error says so: the budget, and
/// `--ignore-fit`.
///
/// # Errors
/// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint)/[`User`](crate::errors::BunsenBlame::User):
/// the context's errors ([`SelectionContext::compose`],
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
    let user =
        |e: BunsenError| BunsenError::constraint(e.problem_message()).with_blame(BunsenBlame::User);
    let composed = context.compose(env, prefix, request, true).map_err(user)?;
    let run = context
        .run_composed(env, Some(universe), &composed)
        .map_err(user)?;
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
        return Err(BunsenError::constraint(message).with_blame(BunsenBlame::User));
    };
    let chosen = env.build(&first.entry.path).map_err(user)?;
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

    /// The budget is three quarters of the device, to a tenth of a gigabyte;
    /// the stage reads it.
    #[test]
    fn test_budget_and_stage() {
        let fit = ModelFit {
            device_bytes: 24_000_000_000,
            widens_half: true,
        };
        assert_eq!(fit.budget_gigabytes(), 18.0);
        let stage = serde_json::to_string(&fit.stage()).unwrap();
        assert!(
            stage.contains("device_gigabytes") && stage.contains("18"),
            "{stage}"
        );
        assert!(stage.contains(FITS), "{stage}");
    }
}
