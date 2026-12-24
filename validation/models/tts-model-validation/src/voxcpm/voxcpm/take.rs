//! bunsen's language models and takes against caramel.py's, in float32,
//! over each row's two takes: the prefill over each voice's key/value prefix,
//! then [`STEPS`] steps teacher-forced (each fed the reference's patch) and
//! free-running (each fed its own) from the take's noise.
//!
//! Each tolerance's worst measurement is its record in the ledger,
//! `validation/tolerances.yml` (`tts::voxcpm::voxcpm`, by name).

use bunsen::support::testing::{
    NamedBound,
    guarded_performance_device,
};

use super::*;
use crate::voxcpm::voxcpm::fixtures::{
    TAKES,
    reference,
};

/// The most a prefill hidden state (the base and residual models' over the
/// text, sampled; `lm_h`, `res_h`) may stray, relative to its largest
/// magnitude.
pub const PREFILL: NamedBound = NamedBound::new("prefill", 7.5e-6);

/// The most the prefill hidden states' sums may stray, relative to their
/// absolute sum (or sum of squares).
pub const PREFILL_SUMS: NamedBound = NamedBound::new("prefill sums", 2e-6);

/// The most a teacher-forced step's stop logits may stray, relative to
/// their largest magnitude.
pub const STEP_STOP_LOGITS: NamedBound = NamedBound::new("step stop logits", 2e-6);

/// The most a teacher-forced step's `lm_h`, `res_h` or `mu` may stray,
/// relative to its largest magnitude.
pub const STEP_HIDDEN: NamedBound = NamedBound::new("step hidden", 3e-6);

/// The most a teacher-forced step's quantizer level may stray; also the
/// distance from a rounding boundary within which a level is masked.
pub const STEP_LEVELS: NamedBound = NamedBound::new("step levels", 6e-5);

/// The most a teacher-forced step's patch (solved from the reference's `mu`,
/// previous patch and noise) may stray, relative to its largest magnitude.
pub const STEP_PATCH: NamedBound = NamedBound::new("step patch", 3e-5);

/// The most a free-running patch may stray, up to the first flip, relative
/// to its largest magnitude.
pub const FREE_RUN_PATCH: NamedBound = NamedBound::new("free-run patch", 6e-4);

/// The most a free-running step's quantizer level may stray, up to the first
/// flip; also the masking distance.
pub const FREE_RUN_LEVELS: NamedBound = NamedBound::new("free-run levels", 1e-3);

/// `_prepare_prefix` over each take's voice: the base model's hidden states
/// over the text and the residual model's (sampled, and their sums), `lm_h`
/// and `res_h`.
fn check_prefill(row: &str) {
    let (device, _memory) = guarded_performance_device();
    let construct = load_construct(row, &device);
    let reference = FixtureFile::load(&reference(row));
    for name in TAKES {
        let r = prefill_report(&construct, &reference, name, &device);
        eprintln!("{row} {name}: {r:?}");
        PREFILL.assert_holds(&format!("{row} {name}: prefill"), r.hidden, &device);
        PREFILL_SUMS.assert_holds(&format!("{row} {name}: prefill sums"), r.sums, &device);
    }
}

/// Each take's [`STEPS`] steps, teacher-forced: the stop logits, `mu`, the
/// patch from the reference's `mu`, the levels and their rounding (a level
/// within [`STEP_LEVELS`] of a boundary masked), `lm_h` and `res_h` after
/// each step.
fn check_ar_steps(row: &str) {
    let (device, _memory) = guarded_performance_device();
    let construct = load_construct(row, &device);
    let reference = FixtureFile::load(&reference(row));
    let mask = STEP_LEVELS.on(&device);
    for name in TAKES {
        let r = teacher_forced_report(&construct, &reference, name, mask, &device);
        eprintln!("{row} {name}: {r:?}");
        let what = |k: &str| format!("{row} {name}: {k}");
        assert_eq!(r.unmasked_flips, 0, "{}: {r:?}", what("levels round apart"));
        assert_eq!(
            r.stop_disagreements,
            0,
            "{}: {r:?}",
            what("decided stops differ")
        );
        STEP_STOP_LOGITS.assert_holds(&what("stop logits"), r.stop_logits, &device);
        STEP_HIDDEN.assert_holds(&what("hidden"), r.hidden, &device);
        STEP_LEVELS.assert_holds(&what("levels"), r.levels, &device);
        STEP_PATCH.assert_holds(&what("patch"), r.patch, &device);
    }
}

/// Each take's [`STEPS`] patches, free-running from the take's noise, up to
/// the first flip (reported): the patches and the levels, each level
/// rounding as the reference's unless masked; the stops reported.
fn check_free_run(row: &str) {
    let (device, _memory) = guarded_performance_device();
    let construct = load_construct(row, &device);
    let reference = FixtureFile::load(&reference(row));
    let mask = FREE_RUN_LEVELS.on(&device);
    for name in TAKES {
        let r = free_run_report(&construct, &reference, name, mask, &device);
        eprintln!("{row} {name}: {r:?}");
        let what = |k: &str| format!("{row} {name}: {k}");
        assert_eq!(r.unmasked_flips, 0, "{}: {r:?}", what("levels round apart"));
        FREE_RUN_PATCH.assert_holds(&what("patch"), r.patch, &device);
        FREE_RUN_LEVELS.assert_holds(&what("levels"), r.levels, &device);
    }
}

/// [`check_prefill`] on each row.
mod prefill {
    use super::*;

    crate::voxcpm_rows!(check_prefill);
}

/// [`check_ar_steps`] on each row.
mod ar_steps {
    use super::*;

    crate::voxcpm_rows!(check_ar_steps);
}

/// [`check_free_run`] on each row.
mod free_run {
    use super::*;

    crate::voxcpm_rows!(check_free_run);
}
