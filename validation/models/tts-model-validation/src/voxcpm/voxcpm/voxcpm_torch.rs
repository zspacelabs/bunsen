//! bunsen against the `voxcpm` package's torch modules (`OpenBMB/VoxCPM` @
//! 300e4260), the parent model's own code, in float32: Caramel-2's weights
//! in those modules, run on the inputs caramel.py's float32 fixtures were
//! made from ([`TORCH`], copied from Caramel-2's
//! [`reference`](super::fixtures::reference) and held to it bitwise by the
//! fixtures' tests); Caramel-2's row alone. The prefill over each
//! voice's key/value prefix, the local encoder, the local diffusion
//! transformer's velocity, and a `flat125` patch (voxcpm's `UnifiedCFM` loop
//! at a constant `cfg_value` of 1.25) at 16 and 7 steps.
//!
//! How the two references compare on the same inputs is in [`TORCH`]'s
//! metadata (`vs_caramel`). Each tolerance's worst measurement is its record
//! in the ledger, `validation/tolerances.yml` (`tts::voxcpm::voxcpm`, by
//! name).

use bunsen::{
    ops::flow::GuidanceWeightSchedule,
    support::testing::{
        NamedBound,
        guarded_performance_device,
    },
};
use serial_test::serial;

use super::*;
use crate::voxcpm::voxcpm::fixtures::{
    TAKES,
    TORCH,
    TORCH_FLAT125_STEPS,
};

/// The most a prefill hidden state (the base and residual models' over the
/// text, sampled; `lm_h`, `res_h`) may stray from voxcpm's, relative to its
/// largest magnitude.
pub const TORCH_PREFILL: NamedBound = NamedBound::new("torch prefill", 2e-5);

/// The most the prefill hidden states' sums may stray from voxcpm's,
/// relative to their absolute sum (or sum of squares).
pub const TORCH_PREFILL_SUMS: NamedBound = NamedBound::new("torch prefill sums", 2.5e-6);

/// The most the local encoder's rows may stray from voxcpm's, relative to
/// their largest magnitude.
pub const TORCH_LOCAL_ENCODER: NamedBound = NamedBound::new("torch local encoder", 1.5e-6);

/// The most a velocity, conditional or unconditional, may stray from
/// voxcpm's, relative to its largest magnitude.
pub const TORCH_VELOCITY: NamedBound = NamedBound::new("torch velocity", 3.5e-6);

/// The most a `flat125` solve's state may stray from voxcpm's after any of
/// its steps, relative to its largest magnitude.
pub const TORCH_FLAT125_PATCH: NamedBound = NamedBound::new("torch flat125 patch", 4e-5);

mod caramel_2 {
    use super::*;

    /// The prefill over each take's voice against voxcpm's
    /// `forward_step` over the voice's filled caches: the base model's
    /// hidden states over the text and the residual model's (sampled, and
    /// their sums), `lm_h` and `res_h`.
    #[test]
    #[serial]
    fn prefill() {
        let (device, _memory) = guarded_performance_device();
        let construct = load_construct(MODEL, &device);
        let torch = FixtureFile::load(TORCH);
        for name in TAKES {
            let r = prefill_report(&construct, &torch, name, &device);
            eprintln!("{name}: {r:?}");
            TORCH_PREFILL.assert_holds(&format!("{name}: prefill"), r.hidden, &device);
            TORCH_PREFILL_SUMS.assert_holds(&format!("{name}: prefill sums"), r.sums, &device);
        }
    }

    /// The local encoder on the fixed patches against `VoxCPMLocEnc`.
    #[test]
    #[serial]
    fn local_encoder() {
        let (device, _memory) = guarded_performance_device();
        let construct = load_construct(MODEL, &device);
        let torch = FixtureFile::load(TORCH);
        let gap = local_encoder_gap(&construct, &torch, &device);
        eprintln!("local encoder: relative gap {gap:.2e}");
        TORCH_LOCAL_ENCODER.assert_holds("local encoder", gap, &device);
    }

    /// The velocity at evaluated steps 1, 8 and 15 of 16 against
    /// `VoxCPMLocDiT` (v2), batched as `UnifiedCFM.solve_euler` batches the
    /// conditional and unconditional rows.
    #[test]
    #[serial]
    fn velocity() {
        let (device, _memory) = guarded_performance_device();
        let construct = load_construct(MODEL, &device);
        let torch = FixtureFile::load(TORCH);
        let gap = velocity_gap(&construct, &torch, &device);
        eprintln!("velocity: relative gap {gap:.2e}");
        TORCH_VELOCITY.assert_holds("velocity", gap, &device);
    }

    /// One patch solved under `flat125` at 16 and 7 steps against
    /// `UnifiedCFM.forward` at `cfg_value` 1.25 from the same noise: the
    /// state after each evaluated step, the last the patch.
    #[test]
    #[serial]
    fn flat125_patch() {
        let (device, _memory) = guarded_performance_device();
        let construct = load_construct(MODEL, &device);
        let torch = FixtureFile::load(TORCH);
        for steps in TORCH_FLAT125_STEPS {
            let mut flow = take_config(&construct, steps).flow;
            flow.weights = GuidanceWeightSchedule::FLAT125;
            let plan = flow.plan();
            let gap = trajectory_gap(
                &construct,
                &torch,
                &plan,
                &format!("flat125_{steps}.trajectory"),
                &device,
            );
            eprintln!("flat125 patch at {steps} steps: relative gap {gap:.2e}");
            TORCH_FLAT125_PATCH.assert_holds(
                &format!("flat125 patch at {steps} steps"),
                gap,
                &device,
            );
        }
    }
}
