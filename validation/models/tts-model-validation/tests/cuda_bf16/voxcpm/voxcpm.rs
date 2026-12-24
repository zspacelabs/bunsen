//! bunsen's Caramel rows (Caramel-2 and its fine-tunes) held in bf16 on CUDA
//! against caramel.py's own bf16 run on each (the release's compute dtype):
//! the prefill, the components on the reference's inputs, and both takes
//! teacher-forced and free-running; and the TTS driver's round trip through
//! Whisper (each row) and its stream twin (Caramel-2) (`driver`).
//!
//! The device is CUDA's, its default float f32; the model loads in bf16 (its
//! stored dtype) under [`LoadPolicy::performance`], the vocoder in f32 (its
//! own; the vocoder is checked in f32 alone). A test binary of its own, so
//! the f32 suites stay off CUDA. Needs `checkpoints`, `gpu-tests` and `cuda`.
//!
//! A bf16 quantizer level keeps bfloat16's 8 significant bits (a grid of
//! 1/32 between 4 and 8, derived), so levels at or near a rounding boundary
//! flip often (in both takes, at the first step): each is masked within
//! [`BF16_STEP_LEVELS`] (or [`BF16_FREE_RUN_LEVELS`]) of a boundary, the
//! share that flips is bounded ([`BF16_LEVEL_FLIPS`]), and what a flip
//! reaches (the teacher-forced state and stop logits) is held over every
//! step; a free run is compared up to its first flip, which is reported.
//!
//! Each tolerance's worst measurement is its record in the ledger,
//! `validation/tolerances.yml` (`tts::voxcpm::voxcpm`, by name).
#![cfg(all(feature = "checkpoints", feature = "gpu-tests", feature = "cuda"))]

use std::sync::Arc;

use bunsen::{
    data::formats::LoadPolicy,
    kits::speech::tts::voxcpm::VoxCpmConstruct,
    support::testing::NamedBound,
};
use burn::{
    prelude::*,
    tensor::DType,
};
use tts_model_validation::{
    voxcpm::voxcpm::{
        MODEL,
        driver::{
            check_round_trip,
            check_stream,
            round_trip,
            stream_gaps,
        },
        fixtures::{
            FixtureFile,
            TAKES,
            reference_bf16,
        },
        flow_patch_gap,
        free_run_report,
        load_construct_with,
        local_encoder_gap,
        model_dtype,
        prefill_report,
        teacher_forced_report,
        time_table_gap,
        velocity_gap,
    },
    voxcpm_rows,
};

/// The most a bf16 prefill hidden state may stray, relative to its largest
/// magnitude.
pub const BF16_PREFILL: NamedBound = NamedBound::new("bf16 prefill", 3e-2);

/// The most the bf16 prefill hidden states' sums may stray, relative to
/// their absolute sum (or sum of squares).
pub const BF16_PREFILL_SUMS: NamedBound = NamedBound::new("bf16 prefill sums", 5e-3);

/// The most a bf16 component's output (the local encoder's rows, a
/// velocity, a time table, a solve's state) may stray, relative to its
/// largest magnitude.
pub const BF16_COMPONENTS: NamedBound = NamedBound::new("bf16 components", 7e-2);

/// The most a bf16 teacher-forced step's stop logits may stray, relative to
/// their largest magnitude, over every step.
pub const BF16_STEP_STOP_LOGITS: NamedBound = NamedBound::new("bf16 step stop logits", 3e-2);

/// The most a bf16 teacher-forced step's `lm_h`, `res_h` or `mu` may stray,
/// relative to its largest magnitude, over every step.
pub const BF16_STEP_HIDDEN: NamedBound = NamedBound::new("bf16 step hidden", 3e-2);

/// The most a bf16 teacher-forced step's quantizer level may stray; also the
/// masking distance.
pub const BF16_STEP_LEVELS: NamedBound = NamedBound::new("bf16 step levels", 0.3);

/// The most of a bf16 teacher-forced take's levels that may round otherwise
/// than the reference's (every one of them masked).
pub const BF16_LEVEL_FLIPS: NamedBound = NamedBound::new("bf16 level flips", 0.05);

/// The most a bf16 teacher-forced step's patch may stray, relative to its
/// largest magnitude.
pub const BF16_STEP_PATCH: NamedBound = NamedBound::new("bf16 step patch", 0.1);

/// The most a bf16 free-running patch may stray, up to the first flip,
/// relative to its largest magnitude.
pub const BF16_FREE_RUN_PATCH: NamedBound = NamedBound::new("bf16 free-run patch", 5e-2);

/// The most a bf16 free-running step's quantizer level may stray, up to the
/// first flip; also the masking distance.
pub const BF16_FREE_RUN_LEVELS: NamedBound = NamedBound::new("bf16 free-run levels", 0.3);

/// The row `row` on CUDA, its model in bf16.
fn construct(
    row: &str,
    device: &Device,
) -> Arc<VoxCpmConstruct> {
    let construct = load_construct_with(row, device, LoadPolicy::performance());
    assert_eq!(
        model_dtype(&construct),
        DType::BF16,
        "{row}: performance() keeps the stored bf16 where CUDA accelerates it"
    );
    construct
}

/// Each take's prefill: the hidden states over the text (sampled, and their
/// sums), `lm_h` and `res_h`.
fn check_prefill(row: &str) {
    let device = Device::cuda(0);
    let construct = construct(row, &device);
    let reference = FixtureFile::load(&reference_bf16(row));
    for name in TAKES {
        let r = prefill_report(&construct, &reference, name, &device);
        eprintln!("{row} {name}: {r:?}");
        BF16_PREFILL.assert_holds(&format!("{row} {name}: prefill"), r.hidden, &device);
        BF16_PREFILL_SUMS.assert_holds(&format!("{row} {name}: prefill sums"), r.sums, &device);
    }
}

/// The local encoder, the velocity, the time tables and one patch's solve at
/// 16 and 7 steps, each on the reference's inputs.
fn check_components(row: &str) {
    let device = Device::cuda(0);
    let construct = construct(row, &device);
    let reference = FixtureFile::load(&reference_bf16(row));
    let gaps = [
        (
            "local encoder",
            local_encoder_gap(&construct, &reference, &device),
        ),
        ("velocity", velocity_gap(&construct, &reference, &device)),
        ("time tables", time_table_gap(&construct, &reference)),
        (
            "flow patch 16",
            flow_patch_gap(&construct, &reference, 16, &device),
        ),
        (
            "flow patch 7",
            flow_patch_gap(&construct, &reference, 7, &device),
        ),
    ];
    eprintln!("{row}: {gaps:?}");
    for (what, gap) in gaps {
        BF16_COMPONENTS.assert_holds(&format!("{row} {what}"), gap, &device);
    }
}

/// Each take's steps, teacher-forced, a level within [`BF16_STEP_LEVELS`] of
/// a boundary masked: the stop logits, the state and `mu` over every step,
/// the levels and the share that flips, the patch from the reference's `mu`.
fn check_ar_steps(row: &str) {
    let device = Device::cuda(0);
    let construct = construct(row, &device);
    let reference = FixtureFile::load(&reference_bf16(row));
    let mask = BF16_STEP_LEVELS.on(&device);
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
        BF16_STEP_STOP_LOGITS.assert_holds(&what("stop logits"), r.stop_logits_all, &device);
        BF16_STEP_HIDDEN.assert_holds(&what("hidden"), r.hidden_all, &device);
        BF16_LEVEL_FLIPS.assert_holds(&what("flips"), r.flip_share(), &device);
        BF16_STEP_LEVELS.assert_holds(&what("levels"), r.levels, &device);
        BF16_STEP_PATCH.assert_holds(&what("patch"), r.patch, &device);
    }
}

/// Each take's patches, free-running from the take's noise, up to the first
/// flip (reported); the stops reported.
fn check_free_run(row: &str) {
    let device = Device::cuda(0);
    let construct = construct(row, &device);
    let reference = FixtureFile::load(&reference_bf16(row));
    let mask = BF16_FREE_RUN_LEVELS.on(&device);
    for name in TAKES {
        let r = free_run_report(&construct, &reference, name, mask, &device);
        eprintln!("{row} {name}: {r:?}");
        let what = |k: &str| format!("{row} {name}: {k}");
        assert_eq!(r.unmasked_flips, 0, "{}: {r:?}", what("levels round apart"));
        BF16_FREE_RUN_PATCH.assert_holds(&what("patch"), r.patch, &device);
        BF16_FREE_RUN_LEVELS.assert_holds(&what("levels"), r.levels, &device);
    }
}

/// The row's round trip
/// ([`RoundTripPlan`](tts_model_validation::voxcpm::voxcpm::driver::RoundTripPlan)),
/// the model in bf16, transcribed
/// by Whisper (f32): within its plan's bound, pooled.
fn check_round_trip_row(row: &str) {
    let device = Device::cuda(0);
    let takes = round_trip(row, construct(row, &device), &device);
    check_round_trip(row, &takes, &device);
}

/// [`check_prefill`] on each row.
mod prefill {
    use super::*;

    voxcpm_rows!(check_prefill);
}

/// [`check_components`] on each row.
mod components {
    use super::*;

    voxcpm_rows!(check_components);
}

/// [`check_ar_steps`] on each row.
mod ar_steps {
    use super::*;

    voxcpm_rows!(check_ar_steps);
}

/// [`check_free_run`] on each row.
mod free_run {
    use super::*;

    voxcpm_rows!(check_free_run);
}

mod driver {
    use super::*;

    /// [`check_round_trip_row`] on each row.
    mod round_trip {
        use super::*;

        voxcpm_rows!(check_round_trip_row);
    }

    /// The stream twin on Caramel-2, the model in bf16: each case streamed
    /// is the synthesis, within the stream's bound.
    mod stream {
        use super::*;

        #[test]
        fn caramel_2() {
            let device = Device::cuda(0);
            check_stream(&stream_gaps(construct(MODEL, &device)), &device);
        }
    }
}
