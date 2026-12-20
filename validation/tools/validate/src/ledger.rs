//! The tolerance ledger, `validation/tolerances.yml`: each named tolerance's
//! worst observed measurement.
//!
//! Every `cargo validate run` asks the tests for a tolerance report
//! ([`TOLERANCE_REPORT_ENV`](bunsen::support::testing::TOLERANCE_REPORT_ENV)),
//! and folds what it reports into the ledger
//! ([`ToleranceLedger::fold`]): each check of a named tolerance or bound
//! ([`ToleranceReportEntry`]) is placed by its scope (its test binary's
//! package's crate, by `models.yml`, and the family whose test path its test
//! is under: `generation::lm_decoder::qwen3`; the crate alone for a test under
//! no family's path), its tolerance's name, and its configuration,
//! the backend and dtype it ran in (`Cuda f32`, `WgpuVulkan f32`, `Cuda
//! bf16`, `Cuda f16`: a check of a `cuda_bf16` target is `bf16`, of a
//! `cuda_f16` target `f16`, [`Dtype::of_target`]). The record there is the
//! worst measurement any row took, with the row, the test and the date
//! ([`LedgerRecord`]):
//!
//! ```yaml
//! generation::lm_decoder::qwen3:
//!   transformers logits:
//!     Cuda f32:
//!       used: 0.4821
//!       relative: 0.01
//!       absolute: 0.03
//!       max_abs: 0.01446
//!       row: qwen3-0.6b
//!       test: lm_decoder::qwen3::greedy::qwen3_0_6b
//!       date: 2026-12-16
//! ```
//!
//! A tolerance is keyed by its scope and its name, as a family's names are
//! distinct and the same name in two families (`transformers logits`) is two
//! tolerances, with values of their own; a tolerance a crate's shared code
//! names for every family (timm's, in `classification`) is measured in each
//! family that checks it. The name is the one a failure
//! message and the tolerance's doc use, so a ledger key and the code read
//! alike; renaming a tolerance strands its record (`cargo validate check`
//! reports it).
//!
//! `used` is the share of its allowance the worst check took: `1.0` is at
//! the bound, and over it the check failed. A run's worst replaces the
//! record when it is worse, or when the run measured the record's row again
//! (the record is then the run's worst: a row that improved does not keep
//! its old value). A near-tie record ([`ToleranceMeasurement::NearTie`])
//! counts the run's steps and the steps that parted, and its worst is the
//! largest margin a step parted at.
//!
//! The fold records; it changes no bound. A measurement over its bound is
//! recorded as it was (the run failed on it) and reported.
//!
//! `cargo validate check` reads the ledger against the tolerances the crates
//! name ([`ToleranceInventory`], each in the scope of the file that names
//! it) and warns ([`ToleranceLedger::warnings`]): on a tolerance with no
//! measurement in its scope, a nonzero measurement more than
//! [`SLACK_WARNING`] times under its bound, a record over its bound, and a
//! record whose tolerance its crate no longer names.

use std::{
    collections::BTreeSet,
    path::Path,
    time::{
        SystemTime,
        UNIX_EPOCH,
    },
};

use bunsen::support::testing::{
    ToleranceMeasurement,
    ToleranceReportEntry,
};
use indexmap::IndexMap;
use serde::{
    Deserialize,
    Serialize,
};

use crate::schedule::{
    CrateSpec,
    Dtype,
    ValidationSchedule,
    under,
};

/// The ledger's file, in the validation workspace.
pub const LEDGER_FILE: &str = "tolerances.yml";

/// How many times under its bound a record may be before `check` warns that
/// the bound is loose.
pub const SLACK_WARNING: f64 = 10.0;

/// The tolerance ledger: by scope ([`ledger_scope`]: a family,
/// `generation::lm_decoder::qwen3`, or a crate), by tolerance name, by
/// configuration (`{backend} {dtype}`), the worst record.
#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ToleranceLedger {
    /// The records, sorted by scope, name and configuration.
    pub scopes: IndexMap<String, IndexMap<String, IndexMap<String, LedgerRecord>>>,
}

/// The ledger scope of test `test` of crate `krate` (its name in
/// `models.yml`): `krate::family`, the family whose test path it is under,
/// or `krate` for a test under none.
pub fn ledger_scope(
    krate: &str,
    spec: &CrateSpec,
    test: &str,
) -> String {
    match spec.family_of_test(test) {
        Some(family) => format!("{krate}::{family}"),
        None => krate.to_string(),
    }
}

/// The crate of ledger scope `scope`: its first level.
fn scope_crate(scope: &str) -> &str {
    scope.split("::").next().unwrap_or(scope)
}

/// Whether `scope` is chosen by `filters` (test-path prefixes, from the
/// crate down; none chooses all): under one, or one under it.
fn chosen_scope(
    filters: &[String],
    scope: &str,
) -> bool {
    filters.is_empty() || filters.iter().any(|f| under(scope, f) || under(f, scope))
}

/// A tolerance's worst measurement in one configuration.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LedgerRecord {
    /// The share of its allowance it took ([`ToleranceMeasurement::used`]);
    /// absent for a near-tie record where no step parted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used: Option<f64>,

    /// A tolerance's relative part on the backend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative: Option<f64>,

    /// A tolerance's absolute part on the backend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub absolute: Option<f64>,

    /// A bound's value, or a near-tie margin, on the backend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<f64>,

    /// A tolerance's largest `|actual - expected|`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_abs: Option<f64>,

    /// A bound's measurement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured: Option<f64>,

    /// A near-tie record's largest margin a step parted at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub largest_parting_margin: Option<f64>,

    /// A near-tie record's steps that parted, over the run that set it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parted: Option<usize>,

    /// A near-tie record's steps, over the run that set it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<usize>,

    /// The row (a model id in `models.yml`) it was measured on; absent for a
    /// test of no row, or a near-tie record where no step parted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row: Option<String>,

    /// The test that measured it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test: Option<String>,

    /// The day it was measured, `YYYY-MM-DD`.
    pub date: String,
}

impl LedgerRecord {
    /// The record of one report entry's measurement, rounded to four
    /// significant digits.
    fn of(
        measurement: &ToleranceMeasurement,
        row: Option<String>,
        test: Option<String>,
        date: &str,
    ) -> Self {
        let mut record = Self {
            used: measurement.used().map(round),
            row,
            test,
            date: date.to_string(),
            ..Self::default()
        };
        match *measurement {
            ToleranceMeasurement::Values {
                rel_abs, max_abs, ..
            } => {
                record.relative = rel_abs.map(|(r, _)| round(r));
                record.absolute = rel_abs.map(|(_, a)| round(a));
                record.max_abs = Some(round(max_abs));
            }
            ToleranceMeasurement::Bound { bound, measured } => {
                record.bound = Some(round(bound));
                record.measured = Some(round(measured));
            }
            ToleranceMeasurement::NearTie {
                bound,
                steps,
                parted,
                largest_parting_margin,
            } => {
                record.bound = Some(round(bound));
                record.steps = Some(steps);
                record.parted = Some(parted);
                record.largest_parting_margin = largest_parting_margin.map(round);
                if largest_parting_margin.is_none() {
                    record.row = None;
                }
            }
        }
        record
    }

    /// Whether it is a near-tie record.
    fn is_near_tie(&self) -> bool {
        self.steps.is_some()
    }

    /// Its `used`, a near-tie record where nothing parted as `0`.
    fn used_or_zero(&self) -> f64 {
        self.used.unwrap_or(0.0)
    }

    /// Whether its allowance is zero: nothing is looser than it.
    fn zero_allowance(&self) -> bool {
        match (self.relative, self.absolute, self.bound) {
            (Some(r), Some(a), _) => r == 0.0 && a == 0.0,
            (_, _, Some(b)) => b == 0.0,
            _ => true,
        }
    }
}

/// `x` to four significant digits.
fn round(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    format!("{x:.3e}").parse().unwrap_or(x)
}

/// What a fold did.
#[derive(Debug, Default, PartialEq)]
pub struct FoldSummary {
    /// The entries folded.
    pub folded: usize,

    /// The entries of no named tolerance (a bare `Tolerance`).
    pub unnamed: usize,

    /// The entries of no crate in `models.yml` (or of no package).
    pub unplaced: usize,

    /// The records the fold changed, as `scope / name / configuration`.
    pub changed: Vec<String>,

    /// The measurements over their bound, as `scope / name / configuration:
    /// row, used`.
    pub over: Vec<String>,
}

/// A run's worst of one ledger key, and every row it measured there.
struct RunWorst {
    record: LedgerRecord,
    rows: BTreeSet<Option<String>>,
    steps: usize,
    parted: usize,
}

impl ToleranceLedger {
    /// Reads the ledger at `path`; a ledger not yet written is empty.
    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The ledger `text` writes.
    pub fn parse(text: &str) -> Result<Self, String> {
        if text
            .lines()
            .all(|l| l.trim().is_empty() || l.trim_start().starts_with('#'))
        {
            return Ok(Self::default());
        }
        serde_saphyr::from_str(text).map_err(|e| e.to_string())
    }

    /// The ledger as its file holds it: a header, then the records.
    pub fn to_yaml(&self) -> Result<String, String> {
        let body = if self.scopes.is_empty() {
            String::new()
        } else {
            serde_saphyr::to_string(self).map_err(|e| e.to_string())?
        };
        Ok(format!(
            "# Each named tolerance's worst observed measurement, by scope, name, and backend and\n\
             # dtype: written by `cargo validate run` (tools/validate/src/ledger.rs). Do not edit.\n\
             {body}"
        ))
    }

    /// Writes the ledger to `path`, through a file beside it.
    pub fn save(
        &self,
        path: &Path,
    ) -> Result<(), String> {
        let partial = path.with_extension("yml.partial");
        std::fs::write(&partial, self.to_yaml()?)
            .and_then(|()| std::fs::rename(&partial, path))
            .map_err(|e| format!("write {}: {e}", path.display()))
    }

    /// Folds a run's tolerance report into the ledger, dated `date`: per
    /// scope ([`ledger_scope`]), tolerance and configuration, the run's worst
    /// replaces the record when it is worse, or when the run measured the
    /// record's row.
    pub fn fold(
        &mut self,
        schedule: &ValidationSchedule,
        entries: &[ToleranceReportEntry],
        date: &str,
    ) -> FoldSummary {
        let mut summary = FoldSummary::default();
        let mut run: IndexMap<(String, String, String), RunWorst> = IndexMap::new();
        for entry in entries {
            let Some(name) = &entry.name else {
                summary.unnamed += 1;
                continue;
            };
            let Some((krate, spec)) = entry
                .package
                .as_deref()
                .and_then(|p| schedule.crates.iter().find(|(_, s)| s.package == p))
            else {
                summary.unplaced += 1;
                continue;
            };
            summary.folded += 1;
            let dtype = Dtype::of_target(entry.binary.as_deref().unwrap_or_default());
            let config = format!("{} {}", entry.backend, dtype.name());
            let scope = ledger_scope(krate, spec, entry.test.as_deref().unwrap_or_default());
            let row = entry
                .test
                .as_deref()
                .and_then(|test| spec.models_of_test(test).first().map(|m| m.to_string()));
            let record =
                LedgerRecord::of(&entry.measurement, row.clone(), entry.test.clone(), date);
            if record.used.is_some_and(|u| u > 1.0) {
                summary.over.push(format!(
                    "{scope} / {name} / {config}: {}, used {}",
                    row.as_deref().unwrap_or("no row"),
                    record.used_or_zero()
                ));
            }
            let (steps, parted) = match entry.measurement {
                ToleranceMeasurement::NearTie { steps, parted, .. } => (steps, parted),
                _ => (0, 0),
            };
            let key = (scope, name.clone(), config);
            match run.get_mut(&key) {
                Some(worst) => {
                    worst.rows.insert(row);
                    worst.steps += steps;
                    worst.parted += parted;
                    if record.used_or_zero() > worst.record.used_or_zero() {
                        worst.record = record;
                    }
                }
                None => {
                    run.insert(
                        key,
                        RunWorst {
                            record,
                            rows: BTreeSet::from([row]),
                            steps,
                            parted,
                        },
                    );
                }
            }
        }
        for ((scope, name, config), mut worst) in run {
            if worst.record.is_near_tie() {
                worst.record.steps = Some(worst.steps);
                worst.record.parted = Some(worst.parted);
            }
            let slot = self
                .scopes
                .entry(scope.clone())
                .or_default()
                .entry(name.clone())
                .or_default();
            let replace = match slot.get(&config) {
                None => true,
                Some(held) => {
                    worst.record.used_or_zero() > held.used_or_zero()
                        || worst.rows.contains(&held.row)
                }
            };
            if replace && slot.get(&config) != Some(&worst.record) {
                let unchanged_but_date = slot.get(&config).is_some_and(|held| {
                    LedgerRecord {
                        date: worst.record.date.clone(),
                        ..held.clone()
                    } == worst.record
                });
                if !unchanged_but_date {
                    summary.changed.push(format!("{scope} / {name} / {config}"));
                    slot.insert(config, worst.record);
                }
            }
        }
        self.sort();
        summary
    }

    /// Sorts the records by scope, name and configuration.
    fn sort(&mut self) {
        self.scopes.sort_keys();
        for names in self.scopes.values_mut() {
            names.sort_keys();
            for configs in names.values_mut() {
                configs.sort_keys();
            }
        }
    }

    /// What `check` warns of, against the tolerances the crates name: a
    /// tolerance with no record in its scope (a family's, or under a crate's
    /// for its shared code's), a shared one (`validation-support`'s) that no
    /// scope has a record of, a nonzero measurement [`SLACK_WARNING`] times
    /// or more under a nonzero bound (a measurement of `0`, or a near-tie
    /// record where nothing parted, says nothing of how loose the bound is),
    /// a record over its bound, and a record whose tolerance neither its
    /// crate nor the shared code names. Only the scopes `filters` choose
    /// (test-path prefixes from the crate down; every scope when empty).
    pub fn warnings(
        &self,
        inventory: &ToleranceInventory,
        filters: &[String],
    ) -> Vec<String> {
        let mut warnings = Vec::new();
        for (scope, names) in &inventory.scopes {
            if !chosen_scope(filters, scope) {
                continue;
            }
            for name in names {
                let measured = self
                    .scopes
                    .iter()
                    .any(|(key, n)| under(key, scope) && n.contains_key(name));
                if !measured {
                    warnings.push(format!("{scope}: `{name}` has no measurement"));
                }
            }
        }
        if filters.is_empty() {
            for name in &inventory.shared {
                if !self.scopes.values().any(|n| n.contains_key(name)) {
                    warnings.push(format!("validation-support: `{name}` has no measurement"));
                }
            }
        }
        for (scope, names) in &self.scopes {
            if !chosen_scope(filters, scope) {
                continue;
            }
            for (name, configs) in names {
                let named = inventory
                    .scopes
                    .iter()
                    .any(|(s, n)| scope_crate(s) == scope_crate(scope) && n.contains(name))
                    || inventory.shared.contains(name);
                if !named {
                    warnings.push(format!(
                        "{scope}: `{name}` is in the ledger, and no tolerance of its crate has the name"
                    ));
                }
                for (config, record) in configs {
                    let at = || {
                        format!(
                            "{} on {}",
                            record.row.as_deref().unwrap_or("no row"),
                            record.date
                        )
                    };
                    match record.used {
                        Some(used) if used > 1.0 => warnings.push(format!(
                            "{scope}: `{name}` on {config} measured over its bound ({used} of it; {})",
                            at()
                        )),
                        Some(used)
                            if used > 0.0
                                && !record.zero_allowance()
                                && used * SLACK_WARNING < 1.0 =>
                        {
                            warnings.push(format!(
                                "{scope}: `{name}` on {config} is more than {SLACK_WARNING}x its worst measurement ({used} of it; {})",
                                at()
                            ));
                        }
                        _ => {}
                    }
                }
            }
        }
        warnings
    }
}

/// The tolerances the validation crates name: each `NamedTolerance::new` or
/// `NamedBound::new` whose name is a string literal, in a crate's `src/` and
/// `tests/` (a `#[cfg(test)] mod` left out: a test's own tolerance is not
/// validation's), each in the scope of the file that names it (the family
/// whose test path the file's module is under, else its crate), and the same
/// in `validation-support`, whose tolerances the crates share.
#[derive(Debug, Default, PartialEq)]
pub struct ToleranceInventory {
    /// Each scope's names, by its ledger scope ([`ledger_scope`]), sorted.
    pub scopes: IndexMap<String, Vec<String>>,

    /// `validation-support`'s, sorted.
    pub shared: Vec<String>,
}

impl ToleranceInventory {
    /// The tolerances the crates of `schedule` name, under `validation`
    /// (each crate at `models/{package}`, the shared code at `support/`).
    pub fn scan(
        schedule: &ValidationSchedule,
        validation: &Path,
    ) -> Result<Self, String> {
        let mut inventory = Self::default();
        for (krate, spec) in &schedule.crates {
            let dir = validation.join("models").join(&spec.package);
            for (file, names) in names_under(&dir.join("src"))?
                .into_iter()
                .chain(names_under(&dir.join("tests"))?)
            {
                let rel = file
                    .strip_prefix(&dir)
                    .map_err(|e| e.to_string())?
                    .to_string_lossy()
                    .into_owned();
                let scope = ledger_scope(krate, spec, &module_path(&rel));
                inventory.scopes.entry(scope).or_default().extend(names);
            }
            inventory.scopes.entry(krate.clone()).or_default();
        }
        for names in inventory.scopes.values_mut() {
            names.sort();
            names.dedup();
        }
        inventory.scopes.retain(|_, names| !names.is_empty());
        inventory.scopes.sort_keys();
        let mut shared: Vec<String> = names_under(&validation.join("support/src"))?
            .into_iter()
            .flat_map(|(_, names)| names)
            .collect();
        shared.sort();
        shared.dedup();
        inventory.shared = shared;
        Ok(inventory)
    }
}

/// The module path of a crate's source file `rel` (from the crate's
/// directory) in its target: `src/lm_decoder/qwen3/greedy.rs` is
/// `lm_decoder::qwen3::greedy`, `tests/cuda_bf16/lm_decoder/qwen3.rs`
/// `lm_decoder::qwen3`; a target's root (`lib.rs`, `main.rs`) and a `mod.rs`
/// are their directory's.
fn module_path(rel: &str) -> String {
    let parts: Vec<&str> = rel.trim_end_matches(".rs").split('/').collect();
    let inner = match parts.as_slice() {
        ["src", "bin", ..] => &[][..],
        ["src", rest @ ..] => rest,
        ["tests", _target, rest @ ..] => rest,
        _ => &[][..],
    };
    let mut path: Vec<&str> = inner.to_vec();
    if path
        .last()
        .is_some_and(|l| matches!(*l, "mod" | "lib" | "main"))
    {
        path.pop();
    }
    path.join("::")
}

/// The names in each `.rs` file under `dir`, by file; none for a missing
/// `dir`.
fn names_under(dir: &Path) -> Result<Vec<(std::path::PathBuf, Vec<String>)>, String> {
    let mut names = Vec::new();
    if !dir.is_dir() {
        return Ok(names);
    }
    let read = |p: &Path| std::fs::read_dir(p).map_err(|e| format!("read {}: {e}", p.display()));
    let mut pending = vec![dir.to_path_buf()];
    while let Some(d) = pending.pop() {
        for entry in read(&d)? {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                let text = std::fs::read_to_string(&path)
                    .map_err(|e| format!("read {}: {e}", path.display()))?;
                names.push((path.clone(), tolerance_names(&text)));
            }
        }
    }
    Ok(names)
}

/// The string-literal names of the `NamedTolerance::new(..)` and
/// `NamedBound::new(..)` calls in a Rust file's `text`, up to its first
/// `#[cfg(test)]` module.
pub fn tolerance_names(text: &str) -> Vec<String> {
    let mut lines: Vec<&str> = Vec::new();
    let mut iter = text.lines().peekable();
    while let Some(line) = iter.next() {
        if line.trim() == "#[cfg(test)]"
            && iter
                .peek()
                .is_some_and(|next| next.trim_start().starts_with("mod "))
        {
            break;
        }
        if !line.trim_start().starts_with("//") {
            lines.push(line);
        }
    }
    let code = lines.join("\n");
    let mut names = Vec::new();
    for call in ["NamedTolerance::new(", "NamedBound::new("] {
        let mut rest = code.as_str();
        while let Some(at) = rest.find(call) {
            rest = rest[at + call.len()..].trim_start();
            if let Some(literal) = rest.strip_prefix('"')
                && let Some(end) = literal.find('"')
            {
                names.push(literal[..end].to_string());
            }
        }
    }
    names
}

/// Today, `YYYY-MM-DD` (UTC).
pub fn today() -> String {
    let days = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() / 86_400) as i64;
    civil_date(days)
}

/// The UTC date `days` after 1970-01-01, `YYYY-MM-DD` (Howard Hinnant's
/// `civil_from_days`).
fn civil_date(days: i64) -> String {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A schedule of two crates, `lm` with rows `a-1` and `b-2` in family
    /// `g::lm`, and `img` with `c` in `g::img`. The tests below are under no
    /// family's path, so in their crate's scope, but where a test says so.
    const SCHEDULE: &str = "crates:
  lm:
    package: lm-model-validation
    families:
      g::lm:
        models:
          a-1: {size: small, gb: 1, core: true, dtypes: [f32, bf16], varies: base}
          b-2: {size: small, gb: 1, core: false, dtypes: [f32], varies: size}
  img:
    package: img-model-validation
    families:
      g::img:
        models:
          c: {size: small, gb: 1, core: true, dtypes: [f32, f16], varies: base}
";

    fn schedule() -> ValidationSchedule {
        ValidationSchedule::parse(SCHEDULE).unwrap()
    }

    /// An entry of `package`'s `binary`, from `test`, on `backend`.
    fn entry(
        package: &str,
        binary: &str,
        test: &str,
        backend: &str,
        name: Option<&str>,
        measurement: ToleranceMeasurement,
    ) -> ToleranceReportEntry {
        ToleranceReportEntry {
            location: "src/lib.rs:1".into(),
            package: Some(package.into()),
            binary: Some(binary.into()),
            test: Some(test.into()),
            backend: backend.into(),
            name: name.map(str::to_string),
            measurement,
        }
    }

    fn values(
        rel_abs: (f64, f64),
        max_abs: f64,
        used: f64,
    ) -> ToleranceMeasurement {
        ToleranceMeasurement::Values {
            rel_abs: Some(rel_abs),
            count: 10,
            max_abs,
            used: Some(used),
            within_rounding: false,
            within_reorder: false,
            within_toy: false,
            relative_needed: [0.0; 3],
        }
    }

    fn logits(
        test: &str,
        backend: &str,
        used: f64,
    ) -> ToleranceReportEntry {
        entry(
            "lm-model-validation",
            "lm_model_validation",
            test,
            backend,
            Some("logits"),
            values((1e-2, 5e-3), used * 5e-3, used),
        )
    }

    fn near_tie(
        test: &str,
        steps: usize,
        margin: Option<f64>,
    ) -> ToleranceReportEntry {
        entry(
            "lm-model-validation",
            "lm_model_validation",
            test,
            "Cuda",
            Some("near tie"),
            ToleranceMeasurement::NearTie {
                bound: 0.02,
                steps,
                parted: usize::from(margin.is_some()),
                largest_parting_margin: margin,
            },
        )
    }

    fn record<'a>(
        ledger: &'a ToleranceLedger,
        krate: &str,
        name: &str,
        config: &str,
    ) -> &'a LedgerRecord {
        &ledger.scopes[krate][name][config]
    }

    /// Each entry is placed by its crate, its name and its backend and
    /// dtype; its row is the model its test's path names; the run's worst
    /// is kept; unnamed and unplaced entries are counted, not folded.
    #[test]
    fn test_fold_places_and_keeps_the_worst() {
        let mut ledger = ToleranceLedger::default();
        let bare = ToleranceMeasurement::Values {
            rel_abs: None,
            count: 1,
            max_abs: 0.0,
            used: None,
            within_rounding: true,
            within_reorder: true,
            within_toy: true,
            relative_needed: [0.0; 3],
        };
        let summary = ledger.fold(
            &schedule(),
            &[
                logits("g::lm::greedy::a_1", "Cuda", 0.2),
                logits("g::lm::greedy::b_2", "Cuda", 0.5),
                logits("g::lm::greedy::a_1", "WgpuVulkan", 0.1),
                entry(
                    "lm-model-validation",
                    "cuda_bf16",
                    "g::lm::bf16::a_1",
                    "Cuda",
                    Some("bf16 logits"),
                    values((5e-2, 0.5), 0.2, 0.4),
                ),
                entry(
                    "img-model-validation",
                    "cuda_f16",
                    "g::img::f16::c",
                    "Cuda",
                    Some("f16 map"),
                    values((0.0, 0.06), 0.03, 0.5),
                ),
                entry("lm-model-validation", "lm", "t", "Cuda", None, bare),
                entry(
                    "other",
                    "other",
                    "t",
                    "Cuda",
                    Some("x"),
                    ToleranceMeasurement::Bound {
                        bound: 1.0,
                        measured: 0.5,
                    },
                ),
            ],
            "2026-12-16",
        );
        assert_eq!(
            (summary.folded, summary.unnamed, summary.unplaced),
            (5, 1, 1)
        );
        assert_eq!(summary.changed.len(), 4, "{summary:?}");
        let cuda = record(&ledger, "lm::g::lm", "logits", "Cuda f32");
        assert_eq!(cuda.row.as_deref(), Some("b-2"));
        assert_eq!(cuda.used, Some(0.5));
        assert_eq!((cuda.relative, cuda.absolute), (Some(1e-2), Some(5e-3)));
        assert_eq!(cuda.date, "2026-12-16");
        assert_eq!(
            record(&ledger, "lm::g::lm", "logits", "WgpuVulkan f32")
                .row
                .as_deref(),
            Some("a-1")
        );
        let bf16 = record(&ledger, "lm::g::lm", "bf16 logits", "Cuda bf16");
        assert_eq!(bf16.row.as_deref(), Some("a-1"));
        assert_eq!(bf16.test.as_deref(), Some("g::lm::bf16::a_1"));
        let f16 = record(&ledger, "img::g::img", "f16 map", "Cuda f16");
        assert_eq!(f16.row.as_deref(), Some("c"));
        assert_eq!(f16.test.as_deref(), Some("g::img::f16::c"));
    }

    /// A test under a family's path is in the family's scope, and a test
    /// under none in its crate's, with no row: the same name in both is two
    /// records.
    #[test]
    fn test_fold_places_by_family() {
        let mut ledger = ToleranceLedger::default();
        ledger.fold(
            &schedule(),
            &[
                logits("g::lm::greedy::a_1", "Cuda", 0.3),
                entry(
                    "lm-model-validation",
                    "lm",
                    "tests::a_1",
                    "Cuda",
                    Some("logits"),
                    values((1e-2, 5e-3), 1e-3, 0.2),
                ),
            ],
            "d1",
        );
        assert_eq!(
            ledger.scopes.keys().collect::<Vec<_>>(),
            ["lm", "lm::g::lm"]
        );
        let family = record(&ledger, "lm::g::lm", "logits", "Cuda f32");
        assert_eq!(family.row.as_deref(), Some("a-1"));
        assert_eq!(record(&ledger, "lm", "logits", "Cuda f32").row, None);
        assert_eq!(
            ledger_scope("lm", &schedule().crates["lm"], "g::lmx::t"),
            "lm"
        );
    }

    /// A later run replaces a record when it is worse, or when it measured
    /// the record's row again; a better value of another row does not.
    #[test]
    fn test_fold_replaces_worse_or_remeasured() {
        let mut ledger = ToleranceLedger::default();
        ledger.fold(
            &schedule(),
            &[logits("g::lm::greedy::b_2", "Cuda", 0.5)],
            "d1",
        );
        // Another row, better: kept.
        let s = ledger.fold(
            &schedule(),
            &[logits("g::lm::greedy::a_1", "Cuda", 0.3)],
            "d2",
        );
        assert!(s.changed.is_empty());
        assert_eq!(
            record(&ledger, "lm::g::lm", "logits", "Cuda f32").date,
            "d1"
        );
        // The same row, better: replaced.
        ledger.fold(
            &schedule(),
            &[logits("g::lm::greedy::b_2", "Cuda", 0.25)],
            "d3",
        );
        let r = record(&ledger, "lm::g::lm", "logits", "Cuda f32");
        assert_eq!((r.used, r.date.as_str()), (Some(0.25), "d3"));
        // Another row, worse: replaced.
        ledger.fold(
            &schedule(),
            &[logits("g::lm::greedy::a_1", "Cuda", 0.75)],
            "d4",
        );
        let r = record(&ledger, "lm::g::lm", "logits", "Cuda f32");
        assert_eq!((r.row.as_deref(), r.date.as_str()), (Some("a-1"), "d4"));
        // The same value again keeps its date.
        let s = ledger.fold(
            &schedule(),
            &[logits("g::lm::greedy::a_1", "Cuda", 0.75)],
            "d5",
        );
        assert!(s.changed.is_empty());
        assert_eq!(
            record(&ledger, "lm::g::lm", "logits", "Cuda f32").date,
            "d4"
        );
    }

    /// A near-tie record counts the run's steps and partings, and keeps the
    /// largest parting margin, with its row; a run where nothing parted has
    /// no row and no `used`.
    #[test]
    fn test_fold_near_ties() {
        let mut ledger = ToleranceLedger::default();
        ledger.fold(
            &schedule(),
            &[
                near_tie("g::lm::greedy::a_1", 10, None),
                near_tie("g::lm::greedy::b_2", 12, Some(0.01)),
                near_tie("g::lm::long::a_1", 30, Some(0.005)),
            ],
            "d1",
        );
        let r = record(&ledger, "lm::g::lm", "near tie", "Cuda f32");
        assert_eq!(
            (r.steps, r.parted, r.largest_parting_margin, r.used),
            (Some(52), Some(2), Some(0.01), Some(0.5))
        );
        assert_eq!(r.row.as_deref(), Some("b-2"));

        let mut quiet = ToleranceLedger::default();
        quiet.fold(
            &schedule(),
            &[near_tie("g::lm::greedy::a_1", 10, None)],
            "d1",
        );
        let r = record(&quiet, "lm::g::lm", "near tie", "Cuda f32");
        assert_eq!((r.used, r.row.as_deref(), r.parted), (None, None, Some(0)));
    }

    /// A measurement over its bound is recorded, and reported.
    #[test]
    fn test_fold_reports_over_the_bound() {
        let mut ledger = ToleranceLedger::default();
        let s = ledger.fold(
            &schedule(),
            &[logits("g::lm::greedy::a_1", "Cuda", 1.5)],
            "d1",
        );
        assert_eq!(s.over, ["lm::g::lm / logits / Cuda f32: a-1, used 1.5"]);
        assert_eq!(
            record(&ledger, "lm::g::lm", "logits", "Cuda f32").used,
            Some(1.5)
        );
    }

    /// The warnings: a named tolerance with no record, a shared one no crate
    /// has, a loose record, one over its bound, one no crate names; a zero
    /// bound, a measurement of `0` under a nonzero one, and a near-tie record
    /// where nothing parted (or one parted at a margin of `0`) are never
    /// loose.
    #[test]
    fn test_warnings() {
        let mut ledger = ToleranceLedger::default();
        ledger.fold(
            &schedule(),
            &[
                logits("g::lm::greedy::a_1", "Cuda", 0.05),
                logits("g::lm::greedy::a_1", "WgpuVulkan", 1.2),
                near_tie("g::lm::greedy::a_1", 10, None),
                entry(
                    "lm-model-validation",
                    "cuda_bf16",
                    "g::lm::bf16::a_1",
                    "Cuda",
                    Some("bf16 near tie"),
                    ToleranceMeasurement::NearTie {
                        bound: 0.5,
                        steps: 10,
                        parted: 1,
                        largest_parting_margin: Some(0.0),
                    },
                ),
                entry(
                    "lm-model-validation",
                    "lm",
                    "g::lm::greedy::a_1",
                    "Cuda",
                    Some("exact"),
                    ToleranceMeasurement::Bound {
                        bound: 1e-5,
                        measured: 0.0,
                    },
                ),
                entry(
                    "lm-model-validation",
                    "lm",
                    "g::lm::greedy::a_1",
                    "Cuda",
                    Some("gone"),
                    ToleranceMeasurement::Bound {
                        bound: 0.0,
                        measured: 0.0,
                    },
                ),
                entry(
                    "img-model-validation",
                    "img",
                    "g::img::photo::c",
                    "Cuda",
                    Some("photo"),
                    values((0.0, 1e-3), 5e-4, 0.5),
                ),
            ],
            "d1",
        );
        let inventory = ToleranceInventory {
            scopes: IndexMap::from([
                (
                    "lm".to_string(),
                    vec![
                        "exact".to_string(),
                        "logits".to_string(),
                        "unmeasured".to_string(),
                    ],
                ),
                ("img".to_string(), vec!["photo".to_string()]),
            ]),
            shared: vec![
                "near tie".to_string(),
                "bf16 near tie".to_string(),
                "long logits".to_string(),
            ],
        };
        let warnings = ledger.warnings(&inventory, &[]);
        assert_eq!(
            warnings,
            [
                "lm: `unmeasured` has no measurement",
                "validation-support: `long logits` has no measurement",
                "lm::g::lm: `gone` is in the ledger, and no tolerance of its crate has the name",
                "lm::g::lm: `logits` on Cuda f32 is more than 10x its worst measurement (0.05 of it; a-1 on d1)",
                "lm::g::lm: `logits` on WgpuVulkan f32 measured over its bound (1.2 of it; a-1 on d1)",
            ]
        );
        // One crate: its own warnings alone.
        assert!(ledger.warnings(&inventory, &["img".to_string()]).is_empty());
    }

    /// The ledger reads back as it is written, under its header; an empty
    /// one is the header alone, and reads as empty.
    #[test]
    fn test_ledger_round_trips() {
        let mut ledger = ToleranceLedger::default();
        let empty = ledger.to_yaml().unwrap();
        assert!(empty.starts_with("# Each named tolerance"));
        assert_eq!(ToleranceLedger::parse(&empty).unwrap(), ledger);
        ledger.fold(
            &schedule(),
            &[
                logits("g::lm::greedy::a_1", "Cuda", 0.123456),
                near_tie("g::lm::greedy::a_1", 10, Some(0.004)),
            ],
            "2026-12-16",
        );
        let text = ledger.to_yaml().unwrap();
        assert_eq!(ToleranceLedger::parse(&text).unwrap(), ledger);
        assert_eq!(
            record(&ledger, "lm::g::lm", "logits", "Cuda f32").used,
            Some(0.1235)
        );
    }

    /// The committed ledger reads, and is as the fold writes it: sorted, and
    /// each configuration's dtype a [`Dtype`]'s name.
    #[test]
    fn test_committed_ledger() {
        let path = crate::validation_dir().join(LEDGER_FILE);
        let text = std::fs::read_to_string(&path).unwrap();
        let ledger = ToleranceLedger::parse(&text).unwrap();
        assert_eq!(ledger.to_yaml().unwrap(), text);
        let dtypes = [Dtype::F32, Dtype::Bf16, Dtype::F16].map(Dtype::name);
        for names in ledger.scopes.values() {
            for configs in names.values() {
                for config in configs.keys() {
                    let dtype = config.rsplit_once(' ').map(|(_, d)| d);
                    assert!(dtype.is_some_and(|d| dtypes.contains(&d)), "{config}");
                }
            }
        }
    }

    /// A file's names: both constructors, a name on the next line, not in a
    /// comment or after a `#[cfg(test)]` module.
    #[test]
    fn test_tolerance_names() {
        let text = r#"
pub const A: NamedTolerance = NamedTolerance::new("a", 1e-2, 5e-3);
pub const B: NamedTolerance = NamedTolerance::new(
    "b two",
    1e-2,
    5e-3,
);
/// NamedBound::new("doc", 1.0)
// NamedBound::new("comment", 1.0)
const C: NamedBound = NamedBound::new("c", 0.02).on_backend(TestBackend::Cuda, 0.2);
fn f(own: f64) -> NamedTolerance { NamedTolerance::new("d", 5e-2, own) }
fn g(name: &'static str) -> NamedBound { NamedBound::new(name, 1.0) }

#[cfg(test)]
mod tests {
    const E: NamedTolerance = NamedTolerance::new("e", 0.0, 1e-6);
}
"#;
        assert_eq!(tolerance_names(text), ["a", "b two", "d", "c"]);
    }

    /// The committed crates' inventory reads, and the LM crates' and the
    /// shared names are there.
    #[test]
    fn test_inventory_scan() {
        let validation = crate::validation_dir();
        let schedule = ValidationSchedule::load(&validation.join("models.yml")).unwrap();
        let inventory = ToleranceInventory::scan(&schedule, &validation).unwrap();
        assert!(
            inventory.scopes["generation::lm_decoder::qwen3"]
                .contains(&"transformers logits".to_string())
        );
        assert!(inventory.scopes["generation::mllama::mllama"].contains(&"pixels".to_string()));
        for name in [
            "timm conv net",
            "timm vision encoder",
            "timm staged vision encoder",
        ] {
            assert!(
                inventory.scopes["classification"].contains(&name.to_string()),
                "{name}"
            );
        }
        for name in ["near tie", "bf16 near tie", "bf16 logits"] {
            assert!(inventory.shared.contains(&name.to_string()), "{name}");
        }
    }

    #[test]
    fn test_civil_date() {
        assert_eq!(civil_date(0), "1970-01-01");
        assert_eq!(civil_date(20_803), "2026-12-16");
        assert_eq!(civil_date(11_016), "2000-02-29");
    }
}
