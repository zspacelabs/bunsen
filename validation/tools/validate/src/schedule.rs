//! The validation schedule, `models.yml`: every model a crate checks.

use std::path::Path;

use indexmap::IndexMap;
use serde::Deserialize;

use crate::profile::{
    Backend,
    Check,
};

/// The validation schedule: the crates, in the file's order.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValidationSchedule {
    /// Each crate, by its name in the validation schedule (`qwen3`, `whisper`).
    pub crates: IndexMap<String, CrateSpec>,
}

/// One validation crate.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrateSpec {
    /// Its package.
    pub package: String,

    /// The features always on when it runs.
    #[serde(default)]
    pub features: Vec<String>,

    /// The feature that builds its ONNX reference, turned on when a chosen
    /// model's model checks need it.
    #[serde(default)]
    pub reference: Option<String>,

    /// Its models, by id (bunsen's row name), in the file's order.
    pub models: IndexMap<String, ModelSpec>,
}

/// One model.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    /// What it fetches, its reference included.
    pub size: Size,

    /// What it fetches on a cold cache, in GB.
    pub gb: f64,

    /// Whether it is a representative: the one model for an architecture
    /// variation.
    pub core: bool,

    /// Whether its model checks need the crate's reference.
    #[serde(default)]
    pub reference: bool,

    /// What it is checked in.
    pub dtypes: Vec<Dtype>,

    /// The variation it stands for, or repeats.
    pub varies: String,

    /// The backend it is checked on whatever the run's: `flex`, the CPU, for
    /// a model too large for a card. A model pinned to `flex` is checked in
    /// `f32` alone.
    #[serde(default)]
    pub backend: Option<Backend>,

    /// The kinds of check its tests have; `[model, driver]` when not given.
    #[serde(default)]
    pub checks: Option<Vec<Check>>,
}

impl ModelSpec {
    /// The kinds of check its tests have.
    pub fn checks(&self) -> Vec<Check> {
        self.checks
            .clone()
            .unwrap_or_else(|| vec![Check::Model, Check::Driver])
    }

    /// The backend it is checked on in a run on `run`.
    pub fn backend_in(
        &self,
        run: Backend,
    ) -> Backend {
        self.backend.unwrap_or(run)
    }
}

/// A model's size, by what it fetches: `small` up to ~1 GB, `medium` up to
/// ~10 GB, `large` more.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Size {
    Small,
    Medium,
    Large,
}

impl Size {
    pub fn name(self) -> &'static str {
        match self {
            Size::Small => "small",
            Size::Medium => "medium",
            Size::Large => "large",
        }
    }
}

/// A dtype a model is checked in: `f32`, or the half precision its
/// checkpoint stores (`bf16`, `f16`), whose checks are a test target of
/// their own built on cuda alone ([`Dtype::half_target`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
    F32,
    Bf16,
    F16,
}

impl Dtype {
    /// The half precisions, each with its test target.
    pub const HALVES: [Dtype; 2] = [Dtype::Bf16, Dtype::F16];

    /// The dtype's name, as `models.yml` and the profiles write it.
    pub fn name(self) -> &'static str {
        match self {
            Dtype::F32 => "f32",
            Dtype::Bf16 => "bf16",
            Dtype::F16 => "f16",
        }
    }

    /// Whether it is a half precision, checked on cuda alone.
    pub fn is_half(self) -> bool {
        self != Dtype::F32
    }

    /// The test target of a crate's checks in a half precision
    /// (`cuda_bf16`, `cuda_f16`), built on cuda alone; `f32`'s checks are
    /// every other target's, so it has none.
    pub fn half_target(self) -> Option<&'static str> {
        match self {
            Dtype::F32 => None,
            Dtype::Bf16 => Some("cuda_bf16"),
            Dtype::F16 => Some("cuda_f16"),
        }
    }

    /// The dtype a test target's checks run in: the half precision whose
    /// [`half_target`](Self::half_target) it is, else `f32`.
    pub fn of_target(target: &str) -> Dtype {
        Dtype::HALVES
            .into_iter()
            .find(|d| d.half_target() == Some(target))
            .unwrap_or(Dtype::F32)
    }
}

/// A dtype a run or a profile asks for: a [`Dtype`], or `half`, each
/// model's stored half precision (`bf16` for the LM rows, `f16` for the
/// Ultralytics rows), so one word asks for every half-precision check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum DtypeSelector {
    F32,
    Bf16,
    F16,
    Half,
}

impl DtypeSelector {
    /// The dtypes it asks for: `half` is every half precision, which a
    /// model's own `dtypes` narrows to the one it stores.
    pub fn dtypes(self) -> &'static [Dtype] {
        match self {
            DtypeSelector::F32 => &[Dtype::F32],
            DtypeSelector::Bf16 => &[Dtype::Bf16],
            DtypeSelector::F16 => &[Dtype::F16],
            DtypeSelector::Half => &Dtype::HALVES,
        }
    }

    /// The dtypes `selectors` ask for, each once, in their order.
    pub fn expand(selectors: &[DtypeSelector]) -> Vec<Dtype> {
        let mut dtypes: Vec<Dtype> = Vec::new();
        for d in selectors.iter().flat_map(|s| s.dtypes()) {
            if !dtypes.contains(d) {
                dtypes.push(*d);
            }
        }
        dtypes
    }
}

impl ValidationSchedule {
    /// Reads the validation schedule at `path`.
    ///
    /// A model pinned to the CPU (`backend: flex`) and checked in another
    /// dtype than `f32` is refused.
    pub fn load(path: &Path) -> Result<ValidationSchedule, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The validation schedule `text` writes, as [`load`](Self::load) reads
    /// it.
    pub fn parse(text: &str) -> Result<ValidationSchedule, String> {
        let schedule: ValidationSchedule =
            serde_saphyr::from_str(text).map_err(|e| e.to_string())?;
        for (krate, spec) in &schedule.crates {
            for (model, m) in &spec.models {
                if m.backend == Some(Backend::Flex) && m.dtypes != [Dtype::F32] {
                    return Err(format!(
                        "{krate} {model} is pinned to flex, the CPU, which checks f32 alone"
                    ));
                }
            }
        }
        Ok(schedule)
    }
}

#[cfg(test)]
mod tests {
    use validation_support::segment;

    use super::*;

    /// The committed validation schedule reads, and its segments are distinct
    /// within a crate.
    #[test]
    fn test_the_schedule_reads() {
        let schedule =
            ValidationSchedule::load(&crate::validation_dir().join("models.yml")).unwrap();
        assert!(schedule.crates.contains_key("qwen3"));
        for (name, spec) in &schedule.crates {
            let mut segments: Vec<String> = spec.models.keys().map(|m| segment(m)).collect();
            let n = segments.len();
            segments.sort();
            segments.dedup();
            assert_eq!(segments.len(), n, "{name}: two models share a segment");
        }
    }

    /// A target's dtype is the half precision it is the target of, else
    /// `f32`; `half` asks for both half precisions, and a list each dtype
    /// once.
    #[test]
    fn test_dtypes_and_targets() {
        for d in Dtype::HALVES {
            assert_eq!(Dtype::of_target(d.half_target().unwrap()), d);
        }
        assert_eq!(Dtype::of_target("cuda_bf16"), Dtype::Bf16);
        assert_eq!(Dtype::of_target("cuda_f16"), Dtype::F16);
        assert_eq!(Dtype::of_target("qwen3_model_validation"), Dtype::F32);
        assert_eq!(Dtype::F32.half_target(), None);
        assert_eq!(
            DtypeSelector::expand(&[DtypeSelector::F32, DtypeSelector::Half]),
            [Dtype::F32, Dtype::Bf16, Dtype::F16]
        );
        assert_eq!(
            DtypeSelector::expand(&[DtypeSelector::F16, DtypeSelector::Half]),
            [Dtype::F16, Dtype::Bf16]
        );
        assert_eq!(DtypeSelector::expand(&[DtypeSelector::Bf16]), [Dtype::Bf16]);
    }

    /// A row lists the dtypes it stores, never the `half` alias.
    #[test]
    fn test_rows_list_real_dtypes() {
        let row = |dtypes: &str| {
            ValidationSchedule::parse(&format!(
                "crates:\n  toy:\n    package: toy-model-validation\n    models:\n      \
                 m: {{size: small, gb: 1, core: true, dtypes: {dtypes}, varies: base}}\n"
            ))
        };
        assert_eq!(
            row("[f32, f16]").unwrap().crates["toy"].models["m"].dtypes,
            [Dtype::F32, Dtype::F16]
        );
        assert!(row("[f32, half]").is_err());
    }
}
