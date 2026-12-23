//! The toy local encoder and local diffusion transformer against
//! caramel.py's.
//!
//! `testdata/voxcpm/` holds a tiny Caramel-2 in the release's layouts
//! (`toy.config.json`, `toy.model.safetensors`) and caramel.py's outputs on
//! it (`toy.io.safetensors`), computed in f32 from the bf16-stored weights
//! (`validation/tools/gen_voxcpm_toy_fixtures.py`), read through
//! [`VoxCpmToy`]. The geometry comes from
//! `toy.config.json`: a 2-layer local encoder of width 16 and a 3-layer local
//! diffusion transformer of width 24, both 4 query heads of 8 over the
//! backbone's 2 key/value heads, under the backbone's `LongRoPE` (its long
//! list). The flow is the release's default: 16 steps (7 when streaming),
//! sway 1, CFG-Zero* and the `cosine125_180` weights, combined in f32.
//!
//! The flow cases are take A's patch 1: its `mu`, the take's patch 0 as the
//! condition, and its noise.
//!
//! Every comparison is within the toy tolerance
//! ([`TOY`](crate::support::testing::TOY): relative `1e-3`, absolute
//! `1e-4`). Measured on wgpu f32, against outputs of magnitude up to about
//! 2.5: the local encoder `6.0e-7`; the time tables `2.8e-5` (16 steps) and
//! `2.3e-5` (7); the velocities `2.3e-5`; the solves `1.2e-5` (16 steps)
//! and `3.5e-6` (7), growing from about `5e-7` over the steps.

use burn::Tensor;
use serial_test::serial;

use crate::{
    burner::tensor::Widening,
    kits::speech::tts::voxcpm::testing::VoxCpmToy,
    ops::flow::{
        EulerFlowConfig,
        EulerFlowPlan,
        FlowGuidance,
        FlowTimeSchedule,
        FlowVelocityField,
        GuidanceWeightSchedule,
    },
    support::testing::{
        ToyFixture,
        assert_io_close,
        guarded_performance_device,
        tensor_to_vec_as,
        testdata,
    },
};

/// The release's flow at `steps`: sway 1, CFG-Zero*, `cosine125_180`,
/// combined in f32.
fn release_plan(steps: usize) -> EulerFlowPlan {
    EulerFlowConfig::new(steps)
        .with_schedule(FlowTimeSchedule::Sway { coef: 1.0 })
        .with_guidance(FlowGuidance::CFG_ZERO_STAR)
        .with_weights(GuidanceWeightSchedule::COSINE125_180)
        .with_combine_widening(Widening::F32)
        .plan()
}

/// Take A's patch 1: its `mu` `[1, 2, H]`, its condition (patch 0) `[1, P,
/// F]` and its noise `[1, P, F]`.
fn patch_one(io: &ToyFixture) -> [Tensor<3>; 3] {
    [
        io.io::<3>("take_a.steps.mu").narrow(0, 1, 1),
        io.io::<3>("take_a.steps.patches").narrow(0, 0, 1),
        io.io::<4>("take_a.noise").narrow(0, 1, 1).squeeze_dim(0),
    ]
}

/// `PatchEncoder` on fixed patches: each patch's row.
#[test]
#[serial]
fn test_toy_local_encoder() {
    let (device, _memory) = guarded_performance_device();
    let toy = VoxCpmToy::load(testdata!("voxcpm"), &device);
    let encoder = toy.local_encoder();
    let io = &toy.io;
    assert_io_close(
        "local_encoder.output",
        encoder.forward(io.io::<4>("local_encoder.input")),
        io.io("local_encoder.output"),
    );
}

/// `FlowEstimator.time_table` over the release's 16- and 7-step times: from
/// the plan's times, and from the reference's own f32 times
/// (`flow.safetensors`). The plan computes its times in f64, the reference
/// in f32, a few ulps apart at most, which the sinusoid's top frequency
/// (an angle of `1000 t`) magnifies: measured, the plan's tables are
/// `2.8e-5` from the reference's and the tables at the reference's times
/// `1.3e-5`; the rest is the two sinusoids' f32 rounding at those angles.
#[test]
#[serial]
fn test_toy_time_tables() {
    let (device, _memory) = guarded_performance_device();
    let toy = VoxCpmToy::load(testdata!("voxcpm"), &device);
    let dit = toy.local_dit();
    let io = &toy.io;
    let schedules = ToyFixture::load_io(testdata!("voxcpm/flow.safetensors"), &device);
    for steps in [16, 7] {
        let key = format!("time_table.{steps}");
        assert_io_close(&key, dit.time_table(&release_plan(steps)), io.io(&key));
        let times = tensor_to_vec_as::<f32, _>(
            &schedules.io::<1>(&format!("schedule.cosine125_180.{steps}.t")),
        );
        assert_io_close(
            &format!("{key} at the reference's times"),
            dit.time_rows(&times[..steps]),
            io.io(&key),
        );
    }
}

/// `FlowEstimator.velocity` at evaluated steps 1, 8 and 15 of 16, from the
/// solve's state there: the conditional rows, then the unconditional ones,
/// as one batch. Under prebuilt rotary tables (the toy's `LongRoPE`), each
/// velocity is the same, bit for bit.
#[test]
#[serial]
fn test_toy_velocity() {
    let (device, _memory) = guarded_performance_device();
    let toy = VoxCpmToy::load(testdata!("voxcpm"), &device);
    let dit = toy.local_dit();
    let io = &toy.io;
    let plan = release_plan(16);
    let [mu, cond, _] = patch_one(io);
    let [_, m, _] = mu.dims();
    let [_, p, _] = cond.dims();
    let rotary = dit.rotary(m, p, p, &device);
    let mut field = dit.field(mu.clone(), cond.clone(), dit.time_table(&plan));
    let mut prebuilt = dit
        .field(mu, cond, dit.time_table(&plan))
        .with_rotary(&rotary);
    let xs = io.io::<4>("velocity.x");
    let outs = io.io::<4>("velocity.out");
    for (k, j) in io.usizes("velocity.j").into_iter().enumerate() {
        let step = plan
            .steps()
            .find(|s| s.index == j)
            .expect("an evaluated step");
        let x = xs.clone().narrow(0, k, 1).squeeze_dim(0);
        let v = field.velocity(x.clone(), &step);
        let v = Tensor::cat(vec![v.conditional, v.unconditional.unwrap()], 0);
        let w = prebuilt.velocity(x, &step);
        Tensor::cat(vec![w.conditional, w.unconditional.unwrap()], 0)
            .into_data()
            .assert_eq(&v.clone().into_data(), true);
        assert_io_close(
            &format!("velocity at step {j}"),
            v,
            outs.clone().narrow(0, k, 1).squeeze_dim(0),
        );
    }
}

/// One patch's solve through the release's compiled flow step, at 16 and 7
/// steps: the state after each evaluated step, the last the patch.
#[test]
#[serial]
fn test_toy_flow_solve() {
    let (device, _memory) = guarded_performance_device();
    let toy = VoxCpmToy::load(testdata!("voxcpm"), &device);
    let dit = toy.local_dit();
    let io = &toy.io;
    let [mu, cond, noise] = patch_one(io);
    for steps in [16, 7] {
        let plan = release_plan(steps);
        let mut field = dit.field(mu.clone(), cond.clone(), dit.time_table(&plan));
        let expected = io.io::<4>(&format!("flow{steps}.trajectory"));
        assert_eq!(expected.dims()[0], plan.step_count() - plan.first_step());
        let mut x = noise.clone();
        for (k, step) in plan.steps().enumerate() {
            let v = field.velocity(x.clone(), &step);
            x = plan.advance(x, v, &step);
            assert_io_close(
                &format!("flow{steps} step {}", step.index),
                x.clone(),
                expected.clone().narrow(0, k, 1).squeeze_dim(0),
            );
        }
        assert_io_close(
            &format!("flow{steps} solve"),
            plan.solve(noise.clone(), &mut field),
            x,
        );
    }
}
