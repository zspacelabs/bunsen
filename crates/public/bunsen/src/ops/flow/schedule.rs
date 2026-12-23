//! Flow time and guidance weight schedules.

use alloc::vec::Vec;
use core::f64::consts::{
    FRAC_PI_2,
    PI,
};

use burn::config::Config;
// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

/// The times an Euler flow solve visits: `steps + 1` times from 1 (the noise)
/// down to 0 (the sample), from `steps` equal intervals, optionally warped.
///
/// ## Discussion
///
/// Sway sampling is F5-TTS's ([Chen et al. 2024][ref:chen2024f5tts]).
///
/// [ref:chen2024f5tts]: https://arxiv.org/abs/2410.06885
#[derive(Config, Copy, Debug, PartialEq)]
pub enum FlowTimeSchedule {
    /// Equal intervals: `t_i = (steps - i) / steps`.
    Uniform,

    /// Sway sampling: each uniform time `t` warped to
    /// `t + coef * (cos(πt/2) - 1 + t)`. The ends stay at 1 and 0; a positive
    /// `coef` spends more of the steps near the noise end (small steps at
    /// large `t`), a negative one near the sample.
    Sway {
        /// The warp's coefficient; 0 is [`Uniform`](Self::Uniform).
        coef: f64,
    },
}

impl FlowTimeSchedule {
    /// The warped time of a uniform time `t`.
    pub fn warp(
        &self,
        t: f64,
    ) -> f64 {
        match *self {
            Self::Uniform => t,
            Self::Sway { coef } => t + coef * ((FRAC_PI_2 * t).cos() - 1.0 + t),
        }
    }

    /// The `steps + 1` times of a solve in `steps` steps, from 1 down to 0.
    pub fn times(
        &self,
        steps: usize,
    ) -> Vec<f64> {
        (0..=steps)
            .map(|i| self.warp((steps - i) as f64 / steps.max(1) as f64))
            .collect()
    }
}

/// The guidance weight at each evaluated step of a guided solve, as a ramp
/// over the evaluated steps.
///
/// Over `m` evaluated steps, step `i` sits at `u = i / max(1, m - 1)`, from 0
/// at the first to 1 at the last.
#[derive(Config, Copy, Debug, PartialEq)]
pub enum GuidanceWeightSchedule {
    /// One weight at every step.
    Constant {
        /// The weight.
        weight: f64,
    },

    /// A linear ramp: `from + (to - from) * u`.
    Linear {
        /// The weight at the first evaluated step.
        from: f64,
        /// The weight at the last evaluated step.
        to: f64,
    },

    /// A raised-cosine ramp: `from + (to - from) * (1 - cos(πu)) / 2`, flat at
    /// both ends.
    Cosine {
        /// The weight at the first evaluated step.
        from: f64,
        /// The weight at the last evaluated step.
        to: f64,
    },
}

impl GuidanceWeightSchedule {
    /// A raised-cosine ramp from 1.25 to 1.80, named `cosine125_180`.
    pub const COSINE125_180: Self = Self::Cosine {
        from: 1.25,
        to: 1.80,
    };
    /// A raised-cosine ramp from 1.30 to 1.85, named `cosine130_185`.
    pub const COSINE130_185: Self = Self::Cosine {
        from: 1.30,
        to: 1.85,
    };
    /// A constant 1.25, named `flat125`.
    pub const FLAT125: Self = Self::Constant { weight: 1.25 };
    /// A linear ramp from 1.20 to 1.85, named `linear120_185`.
    pub const LINEAR120_185: Self = Self::Linear {
        from: 1.20,
        to: 1.85,
    };
    /// The named schedules, by name.
    ///
    /// ## Discussion
    ///
    /// These are caramel.py's `SCHEDULES`, by its names (its `flat` kind is
    /// [`Constant`](Self::Constant)); Caramel-2 guides with `cosine125_180`
    /// by default.
    pub const NAMED: [(&'static str, Self); 4] = [
        ("cosine125_180", Self::COSINE125_180),
        ("cosine130_185", Self::COSINE130_185),
        ("linear120_185", Self::LINEAR120_185),
        ("flat125", Self::FLAT125),
    ];

    /// The schedule of one of the [`NAMED`](Self::NAMED) names.
    pub fn named(name: &str) -> Option<Self> {
        Self::NAMED
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, schedule)| *schedule)
    }

    /// The weight at `u`, from 0 at the first evaluated step to 1 at the
    /// last.
    pub fn weight_at(
        &self,
        u: f64,
    ) -> f64 {
        match *self {
            Self::Constant { weight } => weight,
            Self::Linear { from, to } => from + (to - from) * u,
            Self::Cosine { from, to } => from + (to - from) * ((1.0 - (PI * u).cos()) / 2.0),
        }
    }

    /// The weights of `count` evaluated steps, in order.
    pub fn weights(
        &self,
        count: usize,
    ) -> Vec<f64> {
        let last = count.saturating_sub(1).max(1) as f64;
        (0..count)
            .map(|i| self.weight_at(i as f64 / last))
            .collect()
    }

    /// Whether every weight the schedule names is finite.
    pub fn is_finite(&self) -> bool {
        match *self {
            Self::Constant { weight } => weight.is_finite(),
            Self::Linear { from, to } | Self::Cosine { from, to } => {
                from.is_finite() && to.is_finite()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Uniform` is `steps` equal intervals from 1 to 0; a `Sway` of 0 is
    /// `Uniform`; any `Sway` keeps both ends.
    #[test]
    fn test_flow_time_schedule_ends_and_uniform() {
        assert_eq!(
            FlowTimeSchedule::Uniform.times(4),
            [1.0, 0.75, 0.5, 0.25, 0.0]
        );
        assert_eq!(
            FlowTimeSchedule::Sway { coef: 0.0 }.times(7),
            FlowTimeSchedule::Uniform.times(7)
        );
        for coef in [-1.0, 0.5, 1.0] {
            let times = FlowTimeSchedule::Sway { coef }.times(5);
            assert_eq!(times.len(), 6);
            assert!((times[0] - 1.0).abs() < 1e-15, "{times:?}");
            assert_eq!(times[5], 0.0);
        }
    }

    /// A positive sway pulls every interior time towards 1: at `coef` 1,
    /// `t + cos(πt/2) - 1 + t` is above `t` inside `(0, 1)`.
    #[test]
    fn test_flow_time_schedule_sway() {
        let sway = FlowTimeSchedule::Sway { coef: 1.0 };
        for t in [0.1, 0.25, 0.5, 0.9] {
            let expected = t + ((FRAC_PI_2 * t).cos() - 1.0 + t);
            assert_eq!(sway.warp(t), expected);
            assert!(expected > t);
        }
    }

    /// The ramps run from `from` at the first evaluated step to `to` at the
    /// last; a cosine ramp is half way at the middle; a single step takes
    /// `from`.
    #[test]
    fn test_guidance_weight_schedule_ramps() {
        assert_eq!(
            GuidanceWeightSchedule::Constant { weight: 2.0 }.weights(3),
            [2.0, 2.0, 2.0]
        );
        let linear = GuidanceWeightSchedule::Linear { from: 1.0, to: 2.0 };
        assert_eq!(linear.weights(5), [1.0, 1.25, 1.5, 1.75, 2.0]);
        assert_eq!(linear.weights(1), [1.0]);
        assert!(linear.weights(0).is_empty());
        let cosine = GuidanceWeightSchedule::Cosine { from: 1.0, to: 3.0 };
        let w = cosine.weights(3);
        assert_eq!(w[0], 1.0);
        assert!((w[1] - 2.0).abs() < 1e-15);
        assert_eq!(w[2], 3.0);
    }

    /// The named schedules, by name; an unknown name is `None`.
    #[test]
    fn test_guidance_weight_schedule_named() {
        assert_eq!(
            GuidanceWeightSchedule::named("cosine125_180"),
            Some(GuidanceWeightSchedule::COSINE125_180)
        );
        assert_eq!(
            GuidanceWeightSchedule::named("flat125"),
            Some(GuidanceWeightSchedule::Constant { weight: 1.25 })
        );
        assert_eq!(GuidanceWeightSchedule::named("cosine"), None);
        assert!(
            GuidanceWeightSchedule::NAMED
                .iter()
                .all(|(_, s)| s.is_finite())
        );
        assert!(
            !GuidanceWeightSchedule::Linear {
                from: 1.0,
                to: f64::NAN
            }
            .is_finite()
        );
    }
}
