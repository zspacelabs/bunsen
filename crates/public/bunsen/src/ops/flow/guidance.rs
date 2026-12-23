//! Classifier-free guidance of a flow velocity.

use burn::{
    Tensor,
    config::Config,
};

use crate::{
    burner::tensor::Widening,
    contracts::unpack_shape_contract,
};

/// A flow velocity at one step: the conditional one and, for a guided solve,
/// the unconditional one, of one shape.
#[derive(Clone, Debug)]
pub struct FlowVelocity<const D: usize> {
    /// The conditional velocity, `[batch, ...]`.
    pub conditional: Tensor<D>,

    /// The unconditional velocity, of the conditional's shape; `None` in an
    /// unguided solve.
    pub unconditional: Option<Tensor<D>>,
}

impl<const D: usize> FlowVelocity<D> {
    /// The velocity of an unguided solve.
    pub fn unguided(conditional: Tensor<D>) -> Self {
        Self {
            conditional,
            unconditional: None,
        }
    }

    /// The two velocities of a guided solve.
    pub fn guided(
        conditional: Tensor<D>,
        unconditional: Tensor<D>,
    ) -> Self {
        Self {
            conditional,
            unconditional: Some(unconditional),
        }
    }

    /// The two velocities of a guided solve from one batch of both, `[2 *
    /// batch, ...]`: the conditional rows, then the unconditional ones.
    ///
    /// # Panics
    /// If the batch is odd.
    pub fn from_halves(velocity: Tensor<D>) -> Self {
        let [batch] = unpack_shape_contract!([2 * "batch", ...], &velocity.dims(), &["batch"]);
        let mut halves = velocity.split(batch, 0).into_iter();
        let (Some(conditional), Some(unconditional)) = (halves.next(), halves.next()) else {
            unreachable!("an even batch splits in two")
        };
        Self::guided(conditional, unconditional)
    }
}

/// How the velocities of a step combine into the one an Euler step takes.
///
/// With the conditional velocity `c`, the unconditional `u` and the step's
/// weight `w`:
///
/// - [`None`](Self::None): `c`, unguided;
/// - [`Cfg`](Self::Cfg): classifier-free guidance, `u + w (c - u)`;
/// - [`CfgZeroStar`](Self::CfgZeroStar): CFG-Zero*, `s u + w (c - s u)`, with
///   `u` first scaled by its optimized scale per batch row, `s = <c, u> / (<u,
///   u> + 1e-8)` over the row; and the first steps of a solve are zeroed (no
///   velocity; the sample stays at the noise).
///
/// ## Discussion
///
/// CFG-Zero* is [Fan et al. 2025][ref:fan2025cfgzero]'s;
/// [`CFG_ZERO_STAR`](Self::CFG_ZERO_STAR)'s zero-init fraction is `VoxCPM`'s
/// `UnifiedCFM`'s.
///
/// [ref:fan2025cfgzero]: https://arxiv.org/abs/2503.18886
#[derive(Config, Copy, Debug, PartialEq)]
pub enum FlowGuidance {
    /// No guidance: the conditional velocity.
    None,

    /// Classifier-free guidance.
    Cfg,

    /// CFG-Zero*: classifier-free guidance of an optimally scaled
    /// unconditional velocity, with zero-init steps.
    CfgZeroStar {
        /// The fraction of `steps + 1` that is zeroed: the first
        /// `max(1, floor((steps + 1) * zero_init_fraction))` steps, in `[0,
        /// 1)`.
        zero_init_fraction: f64,
    },
}

impl FlowGuidance {
    /// CFG-Zero* at a zero-init fraction of 0.04.
    pub const CFG_ZERO_STAR: Self = Self::CfgZeroStar {
        zero_init_fraction: 0.04,
    };

    /// Whether the guidance takes an unconditional velocity.
    pub fn is_guided(&self) -> bool {
        !matches!(self, Self::None)
    }

    /// The number of zero-init steps of a solve in `steps` steps: the steps
    /// it skips at the start.
    pub fn zero_init_steps(
        &self,
        steps: usize,
    ) -> usize {
        match *self {
            Self::None | Self::Cfg => 0,
            Self::CfgZeroStar { zero_init_fraction } => {
                // `as` truncates toward zero (saturating below at 0), which is
                // the floor of a non-negative product; it needs no `std` float
                // math.
                let zeroed = ((steps + 1) as f64 * zero_init_fraction) as usize;
                zeroed.max(1).min(steps)
            }
        }
    }

    /// The velocity an Euler step takes, from the step's velocities at
    /// `weight`.
    ///
    /// The guided forms run as `base + w (c - base)`, `base` the unconditional
    /// velocity (its scaled form under
    /// [`CfgZeroStar`](Self::CfgZeroStar)). `widening` names the dtype the
    /// optimized scale's sums and the weighted difference `w (c - base)` are
    /// taken in; the difference itself, `base` and the sum are in `c`'s dtype,
    /// as is the result.
    ///
    /// # Arguments
    /// - `velocity` - the conditional velocity `[batch, ...]` and, when guided,
    ///   the unconditional one of its shape.
    /// - `weight` - the guidance weight `w`.
    /// - `widening` - the dtype of the scale's sums and the weighted
    ///   difference.
    ///
    /// # Returns
    /// `[batch, ...]`.
    ///
    /// # Panics
    /// If the guidance is guided and the unconditional velocity is missing, or
    /// of another shape.
    pub fn combine<const D: usize>(
        &self,
        velocity: FlowVelocity<D>,
        weight: f64,
        widening: Widening,
    ) -> Tensor<D> {
        let FlowVelocity {
            conditional,
            unconditional,
        } = velocity;
        if !self.is_guided() {
            return conditional;
        }
        let unconditional = unconditional.unwrap_or_else(|| {
            panic!("FlowGuidance::combine: {self:?} needs an unconditional velocity")
        });
        let dims = conditional.dims();
        assert_eq!(
            unconditional.dims(),
            dims,
            "FlowGuidance::combine: the unconditional velocity's shape is the conditional's"
        );
        let scope = widening.scope(conditional.dtype());
        let base = match self {
            Self::CfgZeroStar { .. } => {
                let [batch] = unpack_shape_contract!(["batch", ...], &dims, &["batch"]);
                let row: usize = dims[1..].iter().product();
                let pos = scope.widen(conditional.clone()).reshape([batch, row]);
                let neg = scope.widen(unconditional.clone()).reshape([batch, row]);
                let scale = (pos * neg.clone()).sum_dim(1)
                    / (neg.clone() * neg).sum_dim(1).add_scalar(1e-8);
                let mut shape = [1; D];
                shape[0] = batch;
                unconditional * scope.narrow(scale).reshape(shape)
            }
            _ => unconditional,
        };
        base.clone() + scope.narrow(scope.widen(conditional - base).mul_scalar(weight))
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{
        DType,
        Distribution,
    };

    use super::*;
    use crate::support::testing::{
        cpu_device,
        seeded_tensor,
    };

    /// `from_halves` takes the first half of the batch as the conditional
    /// velocity and the second as the unconditional one.
    #[test]
    fn test_flow_velocity_from_halves() {
        let device = cpu_device();
        let v = seeded_tensor::<3>(1, [4, 2, 3], Distribution::Default, &device);
        let halves = FlowVelocity::from_halves(v.clone());
        halves
            .conditional
            .into_data()
            .assert_eq(&v.clone().narrow(0, 0, 2).into_data(), true);
        halves
            .unconditional
            .unwrap()
            .into_data()
            .assert_eq(&v.narrow(0, 2, 2).into_data(), true);
    }

    /// `None` is the conditional velocity, whatever the weight, and ignores an
    /// unconditional one; `Cfg` is `u + w (c - u)`.
    #[test]
    fn test_flow_guidance_none_and_cfg() {
        let device = cpu_device();
        let c = seeded_tensor::<3>(2, [2, 2, 3], Distribution::Default, &device);
        let u = seeded_tensor::<3>(3, [2, 2, 3], Distribution::Default, &device);
        for velocity in [
            FlowVelocity::unguided(c.clone()),
            FlowVelocity::guided(c.clone(), u.clone()),
        ] {
            FlowGuidance::None
                .combine(velocity, 3.0, Widening::NONE)
                .into_data()
                .assert_eq(&c.clone().into_data(), true);
        }
        let got = FlowGuidance::Cfg.combine(
            FlowVelocity::guided(c.clone(), u.clone()),
            1.5,
            Widening::NONE,
        );
        let expected = u.clone() + (c.clone() - u.clone()).mul_scalar(1.5);
        got.into_data().assert_eq(&expected.into_data(), true);
        // At weight 1, guidance is the conditional velocity.
        FlowGuidance::Cfg
            .combine(FlowVelocity::guided(c.clone(), u), 1.0, Widening::NONE)
            .into_data()
            .assert_approx_eq::<f32>(&c.into_data(), Default::default());
    }

    /// CFG-Zero*'s scale is per batch row: an unconditional row that is a
    /// multiple `k` of its conditional row scales back onto it (`s = 1 / k`),
    /// so the combined velocity is the conditional one at any weight.
    #[test]
    fn test_flow_guidance_cfg_zero_star_scale() {
        let device = cpu_device();
        let c = seeded_tensor::<3>(4, [2, 3, 2], Distribution::Default, &device);
        let k = Tensor::<3>::from_data([[[2.0]], [[-0.5]]], &device);
        let u = c.clone() * k;
        let got = FlowGuidance::CFG_ZERO_STAR.combine(
            FlowVelocity::guided(c.clone(), u),
            1.8,
            Widening::NONE,
        );
        got.into_data()
            .assert_approx_eq::<f32>(&c.into_data(), Default::default());
    }

    /// The widening is caramel.py's: the scale's sums and `w (c - base)` in
    /// f32, `base`, `c - base` and the sum in the velocity's dtype. Without
    /// it, everything is in the velocity's dtype.
    #[test]
    fn test_flow_guidance_combine_widening() {
        let device = cpu_device();
        let c = seeded_tensor::<3>(5, [2, 2, 8], Distribution::Default, &device).cast(DType::BF16);
        let u = seeded_tensor::<3>(6, [2, 2, 8], Distribution::Default, &device).cast(DType::BF16);
        let w = 1.8;

        let expected = |widen: DType| {
            let pf = c.clone().cast(widen).reshape([2, 16]);
            let nf = u.clone().cast(widen).reshape([2, 16]);
            let st = (pf * nf.clone()).sum_dim(1) / (nf.clone() * nf).sum_dim(1).add_scalar(1e-8);
            let base = u.clone() * st.cast(DType::BF16).reshape([2, 1, 1]);
            base.clone()
                + (c.clone() - base)
                    .cast(widen)
                    .mul_scalar(w)
                    .cast(DType::BF16)
        };
        for (widening, widen) in [(Widening::F32, DType::F32), (Widening::NONE, DType::BF16)] {
            let got = FlowGuidance::CFG_ZERO_STAR.combine(
                FlowVelocity::guided(c.clone(), u.clone()),
                w,
                widening,
            );
            assert_eq!(got.dtype(), DType::BF16);
            got.into_data()
                .assert_eq(&expected(widen).into_data(), true);
        }
    }

    /// Zero-init steps: at least one for CFG-Zero*, `floor((steps + 1) *
    /// fraction)` past that, never more than the solve; none otherwise.
    #[test]
    fn test_flow_guidance_zero_init_steps() {
        let star = FlowGuidance::CFG_ZERO_STAR;
        assert_eq!(star.zero_init_steps(1), 1);
        assert_eq!(star.zero_init_steps(16), 1);
        assert_eq!(star.zero_init_steps(49), 2);
        assert_eq!(star.zero_init_steps(100), 4);
        assert_eq!(
            FlowGuidance::CfgZeroStar {
                zero_init_fraction: 0.0
            }
            .zero_init_steps(10),
            1
        );
        assert_eq!(FlowGuidance::Cfg.zero_init_steps(49), 0);
        assert_eq!(FlowGuidance::None.zero_init_steps(49), 0);
        assert!(star.is_guided() && FlowGuidance::Cfg.is_guided());
        assert!(!FlowGuidance::None.is_guided());
    }

    /// A guided combine without an unconditional velocity panics.
    #[test]
    #[should_panic(expected = "needs an unconditional velocity")]
    fn test_flow_guidance_missing_unconditional() {
        let c = Tensor::<2>::zeros([1, 2], &cpu_device());
        FlowGuidance::Cfg.combine(FlowVelocity::unguided(c), 2.0, Widening::NONE);
    }
}
