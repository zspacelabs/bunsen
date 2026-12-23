//! The Euler flow solve: its config, plan, steps and velocity seam.

use alloc::{
    format,
    vec,
    vec::Vec,
};

use burn::{
    Tensor,
    config::Config,
};

use super::{
    FlowGuidance,
    FlowTimeSchedule,
    FlowVelocity,
    GuidanceWeightSchedule,
};
use crate::{
    burner::tensor::Widening,
    errors::{
        BunsenResult,
        ConstraintError,
        WithOkOrPanic,
    },
};

/// The velocity of a flow, behind a seam: a model, or a closure over one.
///
/// A closure `FnMut(Tensor<D>, &EulerFlowStep) -> FlowVelocity<D>` is one.
pub trait FlowVelocityField<const D: usize> {
    /// The conditional velocity at `x` and `step` and, when
    /// [`step.guided`](EulerFlowStep::guided), the unconditional one.
    fn velocity(
        &mut self,
        x: Tensor<D>,
        step: &EulerFlowStep,
    ) -> FlowVelocity<D>;
}

impl<const D: usize, F> FlowVelocityField<D> for F
where
    F: FnMut(Tensor<D>, &EulerFlowStep) -> FlowVelocity<D>,
{
    fn velocity(
        &mut self,
        x: Tensor<D>,
        step: &EulerFlowStep,
    ) -> FlowVelocity<D> {
        self(x, step)
    }
}

/// One evaluated step of an Euler flow solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EulerFlowStep {
    /// The step's index in the solve, from 0; the zero-init steps come first
    /// and are never evaluated. A model can index a per-step table by it.
    pub index: usize,

    /// The time at the start of the step.
    pub t: f64,

    /// The time the step covers: its start less its end, positive.
    pub dt: f64,

    /// The guidance weight.
    pub weight: f64,

    /// Whether the field is asked for the unconditional velocity too.
    pub guided: bool,
}

/// An Euler flow solve's settings: its step count, time schedule, guidance,
/// guidance weights, and the widening its guidance combines in.
///
/// [`plan`](Self::plan) tabulates them into an [`EulerFlowPlan`].
#[derive(Config, Copy, Debug, PartialEq)]
pub struct EulerFlowConfig {
    /// The number of steps, positive.
    pub steps: usize,

    /// The times the solve visits.
    #[config(default = "FlowTimeSchedule::Uniform")]
    pub schedule: FlowTimeSchedule,

    /// How a step's velocities combine.
    #[config(default = "FlowGuidance::None")]
    pub guidance: FlowGuidance,

    /// The guidance weight at each evaluated step.
    #[config(default = "GuidanceWeightSchedule::Constant { weight: 1.0 }")]
    pub weights: GuidanceWeightSchedule,

    /// The widening the guidance combines in
    /// ([`FlowGuidance::combine`]).
    #[config(default = "Widening::NONE")]
    pub combine_widening: Widening,
}

impl EulerFlowConfig {
    /// The solve's plan.
    ///
    /// # Errors
    /// A [`ConstraintError`] for zero `steps`, a zero-init fraction outside
    /// `[0, 1)`, or a sway coefficient or weight that is not finite.
    pub fn try_plan(&self) -> BunsenResult<EulerFlowPlan> {
        const OWNER: &str = "EulerFlowConfig";
        let steps = self.steps;
        if steps == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "steps").into());
        }
        if let FlowGuidance::CfgZeroStar { zero_init_fraction } = self.guidance
            && !(0.0..1.0).contains(&zero_init_fraction)
        {
            return Err(ConstraintError::out_of_range(
                OWNER,
                "guidance.zero_init_fraction",
                zero_init_fraction,
                "[0, 1)",
            )
            .into());
        }
        if let FlowTimeSchedule::Sway { coef } = self.schedule
            && !coef.is_finite()
        {
            return Err(
                ConstraintError::out_of_range(OWNER, "schedule.coef", coef, "finite").into(),
            );
        }
        if !self.weights.is_finite() {
            return Err(ConstraintError::out_of_range(
                OWNER,
                "weights",
                format!("{:?}", self.weights),
                "finite",
            )
            .into());
        }

        let times = self.schedule.times(steps);
        let dts = times.windows(2).map(|t| t[0] - t[1]).collect();
        let first_step = self.guidance.zero_init_steps(steps);
        let mut weights = vec![0.0; first_step];
        weights.extend(self.weights.weights(steps - first_step));
        Ok(EulerFlowPlan {
            times,
            dts,
            weights,
            first_step,
            guidance: self.guidance,
            combine_widening: self.combine_widening,
        })
    }

    /// [`try_plan`](Self::try_plan), for settings known to be sound.
    ///
    /// # Panics
    /// When they are not.
    pub fn plan(&self) -> EulerFlowPlan {
        self.try_plan().ok_or_panic()
    }
}

/// An Euler flow solve, tabulated from an [`EulerFlowConfig`]: its times,
/// intervals and weights, and the step its evaluation starts at.
///
/// Step `i` runs from `times[i]` to `times[i + 1]`, an interval
/// `dts[i] = times[i] - times[i + 1]`, and takes
/// `x ← x - dts[i] · v`, `v` the step's combined velocity
/// ([`FlowGuidance::combine`] at `weights[i]`). The zero-init steps,
/// `0..first_step`, have no velocity: the sample stays where it starts, and
/// they are skipped (weight 0).
#[derive(Clone, Debug, PartialEq)]
pub struct EulerFlowPlan {
    times: Vec<f64>,
    dts: Vec<f64>,
    weights: Vec<f64>,
    first_step: usize,
    guidance: FlowGuidance,
    combine_widening: Widening,
}

impl EulerFlowPlan {
    /// The number of steps, zero-init steps included.
    pub fn step_count(&self) -> usize {
        self.dts.len()
    }

    /// The `step_count + 1` times, from 1 down to 0.
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// Each step's interval, its start time less its end time.
    pub fn dts(&self) -> &[f64] {
        &self.dts
    }

    /// Each step's guidance weight; 0 at the zero-init steps.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The first evaluated step: the number of zero-init steps.
    pub fn first_step(&self) -> usize {
        self.first_step
    }

    /// The guidance.
    pub fn guidance(&self) -> FlowGuidance {
        self.guidance
    }

    /// The widening the guidance combines in.
    pub fn combine_widening(&self) -> Widening {
        self.combine_widening
    }

    /// The evaluated steps, in order: `first_step..step_count`.
    pub fn steps(&self) -> impl Iterator<Item = EulerFlowStep> + '_ {
        (self.first_step..self.step_count()).map(|index| EulerFlowStep {
            index,
            t: self.times[index],
            dt: self.dts[index],
            weight: self.weights[index],
            guided: self.guidance.is_guided(),
        })
    }

    /// `x` after one Euler step on `velocity`, the field's velocity at `x`
    /// and `step`: `x - dt · v`, `v` the combined velocity, `dt` in `x`'s
    /// dtype.
    ///
    /// # Panics
    /// As [`FlowGuidance::combine`].
    pub fn advance<const D: usize>(
        &self,
        x: Tensor<D>,
        velocity: FlowVelocity<D>,
        step: &EulerFlowStep,
    ) -> Tensor<D> {
        let v = self
            .guidance
            .combine(velocity, step.weight, self.combine_widening);
        x - v.mul_scalar(step.dt)
    }

    /// The sample the solve reaches from the noise `x0`, through `field`'s
    /// velocity at each evaluated step.
    ///
    /// The noise is the caller's, so a solve is reproducible from given
    /// noise; [`steps`](Self::steps) and [`advance`](Self::advance) run the
    /// same loop a step at a time.
    ///
    /// # Arguments
    /// - `x0` - the noise at time 1, `[batch, ...]`.
    /// - `field` - the velocity.
    ///
    /// # Returns
    /// The sample at time 0, `[batch, ...]`.
    ///
    /// # Panics
    /// As [`FlowGuidance::combine`].
    pub fn solve<const D: usize>(
        &self,
        x0: Tensor<D>,
        field: &mut impl FlowVelocityField<D>,
    ) -> Tensor<D> {
        self.steps().fold(x0, |x, step| {
            let velocity = field.velocity(x.clone(), &step);
            self.advance(x, velocity, &step)
        })
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;

    use super::*;
    use crate::support::testing::{
        assert_scalar_close,
        cpu_device,
        seeded_tensor,
        tensor_to_vec_as,
    };

    /// The defaults: uniform times, unguided, weight 1, no widening.
    #[test]
    fn test_euler_flow_config_defaults() {
        let config = EulerFlowConfig::new(4);
        assert_eq!(config.schedule, FlowTimeSchedule::Uniform);
        assert_eq!(config.guidance, FlowGuidance::None);
        assert_eq!(
            config.weights,
            GuidanceWeightSchedule::Constant { weight: 1.0 }
        );
        assert_eq!(config.combine_widening, Widening::NONE);
    }

    /// A uniform, unguided plan: equal intervals, every step evaluated, the
    /// steps' times and intervals the plan's.
    #[test]
    fn test_euler_flow_plan_uniform_none() {
        let plan = EulerFlowConfig::new(4).plan();
        assert_eq!(plan.step_count(), 4);
        assert_eq!(plan.times(), [1.0, 0.75, 0.5, 0.25, 0.0]);
        assert_eq!(plan.dts(), [0.25; 4]);
        assert_eq!(plan.weights(), [1.0; 4]);
        assert_eq!(plan.first_step(), 0);
        let steps: Vec<EulerFlowStep> = plan.steps().collect();
        assert_eq!(steps.len(), 4);
        assert_eq!(
            steps[1],
            EulerFlowStep {
                index: 1,
                t: 0.75,
                dt: 0.25,
                weight: 1.0,
                guided: false,
            }
        );
    }

    /// Classifier-free guidance evaluates every step, guided, at the
    /// schedule's weights; CFG-Zero* skips its zero-init steps and ramps its
    /// weights over the rest.
    #[test]
    fn test_euler_flow_plan_guided() {
        let cfg = EulerFlowConfig::new(5)
            .with_guidance(FlowGuidance::Cfg)
            .with_weights(GuidanceWeightSchedule::Linear { from: 1.0, to: 2.0 })
            .plan();
        assert_eq!(cfg.first_step(), 0);
        assert_eq!(cfg.weights(), [1.0, 1.25, 1.5, 1.75, 2.0]);
        assert!(cfg.steps().all(|s| s.guided));

        let star = EulerFlowConfig::new(49)
            .with_guidance(FlowGuidance::CFG_ZERO_STAR)
            .with_weights(GuidanceWeightSchedule::Linear { from: 1.0, to: 2.0 })
            .plan();
        assert_eq!(star.first_step(), 2);
        assert_eq!(&star.weights()[..3], [0.0, 0.0, 1.0]);
        assert_eq!(star.weights()[48], 2.0);
        assert_eq!(star.steps().count(), 47);
        assert_eq!(star.steps().next().unwrap().index, 2);
    }

    /// `try_plan` refuses zero steps, a zero-init fraction outside `[0, 1)`,
    /// and a non-finite sway or weight.
    #[test]
    fn test_euler_flow_config_errors() {
        let bad = [
            EulerFlowConfig::new(0),
            EulerFlowConfig::new(4).with_guidance(FlowGuidance::CfgZeroStar {
                zero_init_fraction: 1.0,
            }),
            EulerFlowConfig::new(4).with_guidance(FlowGuidance::CfgZeroStar {
                zero_init_fraction: -0.1,
            }),
            EulerFlowConfig::new(4).with_schedule(FlowTimeSchedule::Sway { coef: f64::NAN }),
            EulerFlowConfig::new(4).with_weights(GuidanceWeightSchedule::Constant {
                weight: f64::INFINITY,
            }),
        ];
        let messages: Vec<_> = bad
            .iter()
            .map(|c| c.try_plan().unwrap_err().to_string())
            .collect();
        assert!(
            messages[0].contains("EulerFlowConfig.steps"),
            "{messages:?}"
        );
        assert!(
            messages[1].contains("guidance.zero_init_fraction"),
            "{messages:?}"
        );
        assert!(messages[3].contains("schedule.coef"), "{messages:?}");
        assert!(messages[4].contains("weights"), "{messages:?}");
    }

    /// The straight-path field `v = (x - d) / t` carries a sample from the
    /// noise at `t = 1` to `d` at `t = 0` along a line, and Euler steps follow
    /// a line exactly: the solve reaches `d` at any schedule. Under guidance
    /// at a constant weight `w`, the combined field is the straight path to
    /// `d_u + w (d_c - d_u)`; CFG-Zero*'s zero-init steps hold the noise until
    /// the first evaluated step, and the path from there still ends at `d`.
    #[test]
    fn test_euler_flow_solve_straight_path_is_exact() {
        let device = cpu_device();
        let noise = seeded_tensor::<3>(7, [2, 3, 4], Distribution::Default, &device);
        let d_c = seeded_tensor::<3>(8, [2, 3, 4], Distribution::Default, &device);
        let d_u = seeded_tensor::<3>(9, [2, 3, 4], Distribution::Default, &device);
        let straight = |x: Tensor<3>, d: &Tensor<3>, t: f64| (x - d.clone()).div_scalar(t);
        let close = |got: Tensor<3>, expected: Tensor<3>| {
            let (got, expected) = (
                tensor_to_vec_as::<f32, _>(&got),
                tensor_to_vec_as::<f32, _>(&expected),
            );
            for (g, e) in got.iter().zip(&expected) {
                assert_scalar_close(*g, *e, 2e-5);
            }
        };

        for schedule in [
            FlowTimeSchedule::Uniform,
            FlowTimeSchedule::Sway { coef: 1.0 },
            FlowTimeSchedule::Sway { coef: -0.5 },
        ] {
            let mut calls = Vec::new();
            let plan = EulerFlowConfig::new(9).with_schedule(schedule).plan();
            let mut field = |x: Tensor<3>, step: &EulerFlowStep| {
                calls.push(step.index);
                FlowVelocity::unguided(straight(x, &d_c, step.t))
            };
            close(plan.solve(noise.clone(), &mut field), d_c.clone());
            assert_eq!(calls, (0..9).collect::<Vec<_>>());

            let plan = EulerFlowConfig::new(9)
                .with_schedule(schedule)
                .with_guidance(FlowGuidance::Cfg)
                .with_weights(GuidanceWeightSchedule::Constant { weight: 1.5 })
                .plan();
            let mut field = |x: Tensor<3>, step: &EulerFlowStep| {
                assert!(step.guided);
                FlowVelocity::guided(straight(x.clone(), &d_c, step.t), straight(x, &d_u, step.t))
            };
            let target = d_u.clone() + (d_c.clone() - d_u.clone()).mul_scalar(1.5);
            close(plan.solve(noise.clone(), &mut field), target);

            // The conditional and unconditional paths agree, so the optimized
            // scale is 1 and the guided field is the straight path.
            let plan = EulerFlowConfig::new(49)
                .with_schedule(schedule)
                .with_guidance(FlowGuidance::CFG_ZERO_STAR)
                .with_weights(GuidanceWeightSchedule::COSINE125_180)
                .plan();
            let mut first = None;
            let mut field = |x: Tensor<3>, step: &EulerFlowStep| {
                if first.is_none() {
                    first = Some(x.clone());
                }
                let v = straight(x, &d_c, step.t);
                FlowVelocity::guided(v.clone(), v)
            };
            close(plan.solve(noise.clone(), &mut field), d_c.clone());
            first
                .unwrap()
                .into_data()
                .assert_eq(&noise.clone().into_data(), true);
        }
    }

    /// The release's guided schedules, against caramel.py's
    /// `_guidance_schedule` in `testdata/voxcpm/flow.safetensors`: every named
    /// weight schedule at 2, 7, 10, 16 and 49 steps, sway 1, CFG-Zero* at
    /// 0.04. The zero-init count is exact and the weights are exact at the
    /// reference's f32; the times and intervals, which the reference computes
    /// in f32 (numpy's f32 `cos`, one ulp off a correctly rounded one at some
    /// times, such as 0.7 and 0.75), are within `1.5e-7` (measured: `9.2e-8`
    /// and `1.04e-7`).
    #[cfg(feature = "store")]
    #[test]
    fn test_euler_flow_plan_matches_release_schedules() {
        use crate::support::testing::{
            ToyFixture,
            testdata,
        };

        let fixture = ToyFixture::load_io(testdata!("voxcpm/flow.safetensors"), &cpu_device());
        let host = |key: &str| tensor_to_vec_as::<f32, _>(&fixture.io::<1>(key));
        let (mut t_gap, mut dt_gap) = (0f64, 0f64);
        for (name, weights) in GuidanceWeightSchedule::NAMED {
            for steps in [2, 7, 10, 16, 49] {
                let key = format!("schedule.{name}.{steps}");
                let plan = EulerFlowConfig::new(steps)
                    .with_schedule(FlowTimeSchedule::Sway { coef: 1.0 })
                    .with_guidance(FlowGuidance::CFG_ZERO_STAR)
                    .with_weights(weights)
                    .plan();
                assert_eq!(
                    fixture.usizes(&format!("{key}.zero")),
                    [plan.first_step()],
                    "{key}"
                );
                let w: Vec<f32> = plan.weights().iter().map(|&w| w as f32).collect();
                assert_eq!(w, host(&format!("{key}.w")), "{key}");
                for (field, got, gap) in [
                    ("t", plan.times(), &mut t_gap),
                    ("dt", plan.dts(), &mut dt_gap),
                ] {
                    let expected = host(&format!("{key}.{field}"));
                    assert_eq!(got.len(), expected.len(), "{key}.{field}");
                    for (g, e) in got.iter().zip(&expected) {
                        *gap = gap.max((g - f64::from(*e)).abs());
                    }
                }
            }
        }
        eprintln!("times off by at most {t_gap:.2e}, intervals by {dt_gap:.2e}");
        assert!(t_gap <= 1.5e-7 && dt_gap <= 1.5e-7);
    }

    /// CFG-Zero* and the Euler update against caramel.py's compiled flow step
    /// on given velocities, from `testdata/voxcpm/flow.safetensors`: one row
    /// and two rows (`x` noise), and `guided` (`x` zero, `dt` one: minus the
    /// combined velocity). Combined in f32, as the release.
    #[cfg(feature = "store")]
    #[test]
    fn test_flow_guidance_combine_matches_release() {
        use crate::support::testing::{
            ToyFixture,
            assert_io_close,
            testdata,
        };

        let fixture = ToyFixture::load_io(testdata!("voxcpm/flow.safetensors"), &cpu_device());
        for case in ["b1", "b2", "guided"] {
            let scope = fixture.scope(&format!("combine.{case}"));
            let scalar = |key: &str| f64::from(tensor_to_vec_as::<f32, _>(&scope.io::<1>(key))[0]);
            let plan = EulerFlowConfig::new(1)
                .with_guidance(FlowGuidance::CFG_ZERO_STAR)
                .with_combine_widening(Widening::F32)
                .plan();
            let step = EulerFlowStep {
                index: 0,
                t: 1.0,
                dt: scalar("dt"),
                weight: scalar("w"),
                guided: true,
            };
            let got = plan.advance(
                scope.io::<3>("x"),
                FlowVelocity::from_halves(scope.io::<3>("velocity")),
                &step,
            );
            assert_io_close(&format!("combine.{case}"), got, scope.io::<3>("out"));
        }
    }
}
