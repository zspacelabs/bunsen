//! # Flow matching
//!
//! An Euler solve of a flow-matching ODE: a sample starts as noise at time 1
//! and steps to time 0 along a velocity, `x ← x - dt · v`, with the step
//! times and the guidance as policy values. No weights live here: the
//! velocity sits behind the [`FlowVelocityField`] seam (a model, or a closure
//! over one), and the noise is the caller's, so a solve is reproducible from
//! given noise.
//!
//! - [`EulerFlowConfig`] holds the policy: the step count, the
//!   [`FlowTimeSchedule`] (uniform, or sway-warped), the [`FlowGuidance`]
//!   (none, classifier-free, or CFG-Zero*), the [`GuidanceWeightSchedule`]
//!   (constant, linear or cosine over the evaluated steps), and the
//!   [`Widening`](crate::burner::tensor::Widening) the guidance combines in.
//! - [`EulerFlowConfig::plan`] tabulates it into an [`EulerFlowPlan`]: the
//!   times, intervals and weights, and the first evaluated step (CFG-Zero*
//!   skips its zero-init steps).
//! - [`EulerFlowPlan::solve`] runs the loop from given noise;
//!   [`EulerFlowPlan::steps`] and [`EulerFlowPlan::advance`] run it a step at a
//!   time, for a caller that does work between steps.
//! - At each evaluated step the field returns a [`FlowVelocity`] (the
//!   conditional velocity and, when guided, the unconditional one) for an
//!   [`EulerFlowStep`]: its index (for a per-step table, such as a time
//!   embedding computed once per plan), time, interval and weight.
//!   [`FlowGuidance::combine`] makes the one velocity the step takes.
//!
//! ```
//! use bunsen::{
//!     ops::flow::{
//!         EulerFlowConfig,
//!         EulerFlowStep,
//!         FlowGuidance,
//!         FlowTimeSchedule,
//!         FlowVelocity,
//!         GuidanceWeightSchedule,
//!     },
//!     support::testing::cpu_device,
//! };
//! use burn::Tensor;
//!
//! let device = cpu_device();
//! let plan = EulerFlowConfig::new(10)
//!     .with_schedule(FlowTimeSchedule::Sway { coef: 1.0 })
//!     .with_guidance(FlowGuidance::Cfg)
//!     .with_weights(GuidanceWeightSchedule::Constant { weight: 2.0 })
//!     .plan();
//!
//! // Straight paths from the noise to `target` (conditional) and to zero
//! // (unconditional): guided at weight 2, the solve lands on `2 * target`.
//! let target = Tensor::<2>::ones([1, 4], &device);
//! let mut field = |x: Tensor<2>, step: &EulerFlowStep| {
//!     FlowVelocity::guided(
//!         (x.clone() - target.clone()).div_scalar(step.t),
//!         x.div_scalar(step.t),
//!     )
//! };
//! let noise = Tensor::<2>::zeros([1, 4], &device);
//! let sample = plan.solve(noise, &mut field);
//! sample.into_data().assert_approx_eq::<f32>(
//!     &target.mul_scalar(2.0).into_data(),
//!     Default::default(),
//! );
//! ```
//!
//! The rest of diffusion sampling (noise schedules over β, prediction types
//! other than a velocity, other steppers, masked discrete denoising) is not
//! here; a sampler that needs them builds on the same seam.
//!
//! ## Discussion
//!
//! `VoxCPM`'s `UnifiedCFM` solves with sway 1, CFG-Zero* at a zero-init
//! fraction of 0.04, and a constant weight (its `cfg_value`), all in the
//! model's dtype ([`Widening::NONE`](crate::burner::tensor::Widening::NONE)).
//! caramel.py (Caramel-2) is the same loop with a weight schedule by name
//! ([`GuidanceWeightSchedule::NAMED`]; `cosine125_180` by default, 16 steps,
//! 7 when streaming), and combines in f32
//! ([`Widening::F32`](crate::burner::tensor::Widening::F32)). Sway sampling
//! is F5-TTS's ([Chen et al. 2024][ref:chen2024f5tts]); CFG-Zero* is
//! [Fan et al. 2025][ref:fan2025cfgzero]'s.
//!
//! [ref:chen2024f5tts]: https://arxiv.org/abs/2410.06885
//! [ref:fan2025cfgzero]: https://arxiv.org/abs/2503.18886

mod euler;
mod guidance;
mod schedule;

pub use euler::*;
pub use guidance::*;
pub use schedule::*;
