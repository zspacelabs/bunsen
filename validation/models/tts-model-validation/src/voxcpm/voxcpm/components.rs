//! bunsen's local encoder, local diffusion transformer and flow against
//! caramel.py's, in float32, on each row: each on the reference's own inputs
//! (take A's patch 1: its `mu`, the take's patch 0 as the condition, its
//! noise).
//!
//! Each tolerance's worst measurement is its record in the ledger,
//! `validation/tolerances.yml` (`tts::voxcpm::voxcpm`, by name).

use bunsen::{
    ops::flow::GuidanceWeightSchedule,
    support::testing::{
        NamedBound,
        guarded_performance_device,
    },
};

use super::*;
use crate::voxcpm::voxcpm::fixtures::reference;

/// The most the local encoder's rows may stray, relative to their largest
/// magnitude.
pub const LOCAL_ENCODER: NamedBound = NamedBound::new("local encoder", 2e-6);

/// The most a velocity, conditional or unconditional, may stray, relative
/// to its largest magnitude.
pub const VELOCITY: NamedBound = NamedBound::new("velocity", 5e-6);

/// The most the flow's times and intervals may stray from the reference's:
/// the plan's are computed in f64, the reference's in f32.
pub const SCHEDULE_TIMES: NamedBound = NamedBound::new("schedule times", 1.5e-7);

/// The most a time table may stray, relative to its largest magnitude.
pub const TIME_TABLE: NamedBound = NamedBound::new("time table", 1e-6);

/// The most a solve's state may stray after any of its steps, relative to
/// its largest magnitude.
pub const FLOW_PATCH: NamedBound = NamedBound::new("flow patch", 1.2e-5);

/// `PatchEncoder` on fixed patches: each patch's row.
fn check_local_encoder(row: &str) {
    let (device, _memory) = guarded_performance_device();
    let construct = load_construct(row, &device);
    let reference = FixtureFile::load(&reference(row));
    let gap = local_encoder_gap(&construct, &reference, &device);
    eprintln!("{row} local encoder: relative gap {gap:.2e}");
    LOCAL_ENCODER.assert_holds(&format!("{row} local encoder"), gap, &device);
}

/// `FlowEstimator.velocity` at evaluated steps 1, 8 and 15 of 16, from the
/// solve's state there: the conditional rows, then the unconditional ones.
fn check_velocity(row: &str) {
    let (device, _memory) = guarded_performance_device();
    let construct = load_construct(row, &device);
    let reference = FixtureFile::load(&reference(row));
    let gap = velocity_gap(&construct, &reference, &device);
    eprintln!("{row} velocity: relative gap {gap:.2e}");
    VELOCITY.assert_holds(&format!("{row} velocity"), gap, &device);
}

/// `_guidance_schedule` for the four presets at 7, 10 and 16 steps: the
/// zero-init steps and the weights exactly, the times and intervals within
/// [`SCHEDULE_TIMES`]; and `FlowEstimator.time_table` over `cosine125_180`'s
/// times at 16 and 7 steps.
fn check_schedule(row: &str) {
    let (device, _memory) = guarded_performance_device();
    let construct = load_construct(row, &device);
    let reference = FixtureFile::load(&reference(row));
    let mut times_gap = 0f64;
    for (name, weights) in GuidanceWeightSchedule::NAMED {
        for steps in [7, 10, 16] {
            let key = format!("schedule.{name}.{steps}");
            let mut flow = take_config(&construct, steps).flow;
            flow.weights = weights;
            let plan = flow.plan();
            assert_eq!(
                reference.ints(&format!("{key}.zero")),
                [plan.first_step() as i64],
                "{row} {key}"
            );
            let w: Vec<f32> = plan.weights().iter().map(|&w| w as f32).collect();
            assert_eq!(w, reference.floats(&format!("{key}.w")), "{row} {key}");
            for (field, got) in [("t", plan.times()), ("dt", plan.dts())] {
                let got: Vec<f32> = got.iter().map(|&x| x as f32).collect();
                let want = reference.floats(&format!("{key}.{field}"));
                times_gap = times_gap.max(absolute_gap(&got, &want));
            }
        }
    }
    let table_gap = time_table_gap(&construct, &reference);
    eprintln!(
        "{row} schedule: times gap {times_gap:.2e}, time tables relative gap {table_gap:.2e}"
    );
    SCHEDULE_TIMES.assert_holds(&format!("{row} schedule times"), times_gap, &device);
    TIME_TABLE.assert_holds(&format!("{row} time tables"), table_gap, &device);
}

/// One patch's solve through the release's flow at 16 and 7 steps: the
/// state after each evaluated step, the last the patch.
fn check_flow_patch(row: &str) {
    let (device, _memory) = guarded_performance_device();
    let construct = load_construct(row, &device);
    let reference = FixtureFile::load(&reference(row));
    for steps in [16, 7] {
        let gap = flow_patch_gap(&construct, &reference, steps, &device);
        eprintln!("{row} flow patch at {steps} steps: relative gap {gap:.2e}");
        FLOW_PATCH.assert_holds(&format!("{row} flow patch at {steps} steps"), gap, &device);
    }
}

/// [`check_local_encoder`] on each row.
mod local_encoder {
    use super::*;

    crate::voxcpm_rows!(check_local_encoder);
}

/// [`check_velocity`] on each row.
mod velocity {
    use super::*;

    crate::voxcpm_rows!(check_velocity);
}

/// [`check_schedule`] on each row.
mod schedule {
    use super::*;

    crate::voxcpm_rows!(check_schedule);
}

/// [`check_flow_patch`] on each row.
mod flow_patch {
    use super::*;

    crate::voxcpm_rows!(check_flow_patch);
}
