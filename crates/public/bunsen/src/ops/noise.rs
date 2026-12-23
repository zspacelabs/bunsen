//! # Noise as a value
//!
//! [`NoiseOptions`] is a [`Distribution`] plus an optional [`ClampOptions`],
//! held as one value object, with [`NoiseOptions::noise`] and
//! [`NoiseOptions::noise_like`] to sample it. `DropBlockOptions` carries one
//! to refill dropped regions.
//!
//! [`SeededNormalNoise`] is standard normal noise drawn on the host from a
//! seed by a fixed algorithm: the same values for a seed on every backend and
//! device, and whatever the backend's random numbers, for a caller whose
//! output must follow from its seed alone (a generated take).

use alloc::vec::Vec;

use burn::{
    module::{
        Content,
        ModuleDisplay,
        ModuleDisplayDefault,
    },
    prelude::{
        Shape,
        Tensor,
        TensorData,
    },
    tensor::{
        Device,
        Distribution,
    },
};
use num_traits::Float;
use serde::{
    Deserialize,
    Serialize,
};

use crate::{
    burner::distribution::DistributionDisplayAdapter,
    ops::clamp::ClampOptions,
};

/// Noise Configuration.
///
/// Carries a [`Distribution`] and an optional [`ClampOptions`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoiseOptions {
    /// The noise distribution.
    pub distribution: Distribution,

    /// The noise clip range.
    pub clamp: Option<ClampOptions>,
}

impl ModuleDisplay for NoiseOptions {}
impl ModuleDisplayDefault for NoiseOptions {
    fn content(
        &self,
        content: Content,
    ) -> Option<Content> {
        Some(
            content
                .add(
                    "distribution",
                    &DistributionDisplayAdapter::new(self.distribution),
                )
                .add("clamp", &self.clamp),
        )
    }
}

impl Default for NoiseOptions {
    fn default() -> Self {
        Self {
            distribution: Distribution::Default,
            clamp: None,
        }
    }
}

impl NoiseOptions {
    /// Extends the config with the given [`Distribution`].
    pub fn with_distribution(
        self,
        distribution: Distribution,
    ) -> Self {
        Self {
            distribution,
            ..self
        }
    }

    /// Extends the config with the given [`ClampOptions`].
    pub fn with_clamp<C>(
        self,
        clamp: C,
    ) -> Self
    where
        C: Into<Option<ClampOptions>>,
    {
        Self {
            clamp: clamp.into(),
            ..self
        }
    }

    /// Generates noise.
    ///
    /// Noise is drawn from the distribution; and optionally clamped.
    ///
    /// # Arguments
    ///
    /// - `shape` - the shape of the noise tensor to generate.
    /// - `device` - the device to build the tensor on.
    ///
    /// # Returns
    ///
    /// A new tensor with the given shape and device, filled with noise.
    pub fn noise<S, const D: usize>(
        &self,
        shape: S,
        device: &Device,
    ) -> Tensor<D>
    where
        S: Into<Shape>,
    {
        let noise = Tensor::random(shape.into(), self.distribution, device);
        match &self.clamp {
            None => noise,
            Some(clamp_cfg) => clamp_cfg.clamp(noise),
        }
    }

    /// Generates noise like a reference tensor.
    ///
    /// # Arguments
    ///
    /// - `tensor`: A reference tensor to match the shape and device.
    ///
    /// # Returns
    ///
    /// A new tensor with the same shape and device as the reference.
    pub fn noise_like<const D: usize>(
        &self,
        tensor: &Tensor<D>,
    ) -> Tensor<D> {
        self.noise(tensor.shape(), &tensor.device())
    }
}

/// Standard normal noise drawn on the host from a seed: a fixed algorithm,
/// so a seed's values are the same on every backend, device and build, and
/// depend on nothing else (not the backend's random numbers, not a global
/// seed).
///
/// The draws: `SplitMix64` from the seed, each output's top 53 bits a
/// uniform; each pair of uniforms through the Box–Muller transform, in
/// `f64`, to two normals, `r cos θ` then `r sin θ`, with
/// `r = sqrt(-2 ln u₁)` (`u₁` in `(0, 1]`) and `θ = 2π u₂` (`u₂` in
/// `[0, 1)`). An iterator of `f64`, endless; [`tensor`](Self::tensor) fills
/// a tensor in row-major order, each value rounded to `f32`, so a tensor's
/// leading rows are the same whatever its leading dimension.
///
/// ```
/// use bunsen::ops::noise::SeededNormalNoise;
///
/// let a: Vec<f64> = SeededNormalNoise::new(697).take(4).collect();
/// let b: Vec<f64> = SeededNormalNoise::new(697).take(4).collect();
/// assert_eq!(a, b);
/// assert_ne!(a, SeededNormalNoise::new(698).take(4).collect::<Vec<_>>());
/// ```
#[derive(Clone, Debug)]
pub struct SeededNormalNoise {
    /// The `SplitMix64` state.
    state: u64,

    /// The second normal of the last pair, not yet drawn.
    pending: Option<f64>,
}

impl SeededNormalNoise {
    /// The noise of `seed`, from its first value.
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed,
            pending: None,
        }
    }

    /// The next `SplitMix64` output.
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A tensor of `shape` filled with the noise of `seed`, from its first
    /// value, row-major, at the device's default float dtype.
    pub fn tensor<const D: usize>(
        seed: u64,
        shape: [usize; D],
        device: &Device,
    ) -> Tensor<D> {
        let n = shape.iter().product();
        let values: Vec<f32> = Self::new(seed).take(n).map(|x| x as f32).collect();
        Tensor::from_data(TensorData::new(values, shape), device)
    }
}

impl Iterator for SeededNormalNoise {
    type Item = f64;

    fn next(&mut self) -> Option<f64> {
        if let Some(x) = self.pending.take() {
            return Some(x);
        }
        const UNIT: f64 = 1.0 / (1u64 << 53) as f64;
        let u1 = ((self.next_u64() >> 11) + 1) as f64 * UNIT;
        let u2 = (self.next_u64() >> 11) as f64 * UNIT;
        let r = Float::sqrt(-2.0 * Float::ln(u1));
        let (sin, cos) = Float::sin_cos(2.0 * core::f64::consts::PI * u2);
        self.pending = Some(r * sin);
        Some(r * cos)
    }
}

#[cfg(test)]
mod tests {
    use burn::module::DisplaySettings;
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        assert_rate_close,
        cpu_device,
        tensor_to_vec_as,
    };

    /// The first values of two seeds, pinned (python3's `math` over the same
    /// draws); a long run's mean and variance are a standard normal's.
    #[test]
    fn test_seeded_normal_noise() {
        let pinned: [(u64, [f64; 6]); 2] = [
            (
                697,
                [
                    0.6661307637485576,
                    -0.02718011920301824,
                    0.2355082344387678,
                    -0.8842116560887713,
                    -1.233587672097698,
                    -0.37384157742942165,
                ],
            ),
            (
                0,
                [
                    -0.452757740217458,
                    0.20776603893419193,
                    2.650605812079669,
                    -0.4904228253986477,
                    -0.9886041246243269,
                    1.8721013803315418,
                ],
            ),
        ];
        for (seed, want) in pinned {
            for (got, want) in SeededNormalNoise::new(seed).zip(want) {
                assert!((got - want).abs() < 1e-12, "seed {seed}: {got} vs {want}");
            }
        }
        let n = 100_000;
        let xs: Vec<f64> = SeededNormalNoise::new(697).take(n).collect();
        let mean = xs.iter().sum::<f64>() / n as f64;
        let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
        // python3 over the same draws: mean 4.8e-4, variance 0.99910.
        assert!(mean.abs() < 2e-3, "{mean}");
        assert!((var - 1.0).abs() < 5e-3, "{var}");
    }

    /// A tensor of the noise is its values, row-major, rounded to `f32`; a
    /// tensor of more rows begins with a shorter one's.
    #[test]
    fn test_seeded_normal_noise_tensor() {
        let device = cpu_device();
        let small = SeededNormalNoise::tensor::<3>(7, [2, 3, 4], &device);
        let big = SeededNormalNoise::tensor::<3>(7, [5, 3, 4], &device);
        let want: Vec<f32> = SeededNormalNoise::new(7)
            .take(24)
            .map(|x| x as f32)
            .collect();
        assert_eq!(small.dims(), [2, 3, 4]);
        assert_eq!(tensor_to_vec_as::<f32, _>(&small), want);
        assert_eq!(tensor_to_vec_as::<f32, _>(&big.narrow(0, 0, 2)), want);
    }

    /// `NoiseOptions` displays its distribution and its nested clamp.
    #[test]
    fn test_noise_config_display() {
        let config = NoiseOptions::default().with_clamp(ClampOptions::new(0.5, 1.0));
        let settings = DisplaySettings::default();

        assert_eq!(
            config.format(settings),
            indoc::indoc! {r#"
                NoiseOptions {
                  distribution: Distribution::Default
                  clamp: ClampOptions {
                      min: 0.5
                      max: 1
                    }
                }"#
            }
        )
    }

    /// `NoiseOptions` defaults to `Distribution::Default` with no clamp;
    /// `with_clamp` takes a value, an `Option`, or `None` to clear it.
    #[test]
    fn test_noise_default() {
        let cfg = NoiseOptions::default();
        assert_eq!(
            cfg,
            NoiseOptions {
                distribution: Distribution::Default,
                clamp: None
            }
        );

        let cfg = NoiseOptions::default()
            .with_distribution(Distribution::Bernoulli(0.3))
            .with_clamp(ClampOptions::default());
        assert_eq!(
            cfg,
            NoiseOptions {
                distribution: Distribution::Bernoulli(0.3),
                clamp: Some(ClampOptions::default())
            }
        );

        let cfg = NoiseOptions::default().with_clamp(Some(ClampOptions::default()));
        assert_eq!(
            cfg,
            NoiseOptions {
                distribution: Distribution::Default,
                clamp: Some(ClampOptions::default())
            }
        );

        let cfg = NoiseOptions::default()
            .with_clamp(ClampOptions::default())
            .with_clamp(None);
        assert_eq!(
            cfg,
            NoiseOptions {
                distribution: Distribution::Default,
                clamp: None,
            }
        );
    }

    /// `noise_like` matches the reference's shape and device; a `min: 0.5`
    /// clamp over uniform `[0, 1)` noise lands half the values on exactly
    /// `0.5`, none at or above 1.
    #[test]
    #[serial]
    fn test_noise_like_default_clamp() {
        let device = cpu_device();

        let reference: Tensor<2> = Tensor::ones([100, 100], &device);
        let numel = reference.shape().num_elements() as f64;

        let noise = NoiseOptions::default()
            .with_clamp(ClampOptions::default().with_min(0.5))
            .noise_like(&reference);

        assert_eq!(noise.shape(), reference.shape());
        assert_eq!(noise.device(), reference.device());

        // * Half of values should be exactly 0.5
        // * All values should be in [0.5, 1.0)

        // count 0.5
        let count_05 = noise
            .clone()
            .equal_elem(0.5)
            .int()
            .sum()
            .into_scalar::<f64>();
        assert_rate_close(count_05 / numel, 0.5, numel as usize, 6.0);

        let count_ge_1 = noise
            .clone()
            .greater_equal_elem(1.0)
            .int()
            .sum()
            .into_scalar::<i64>();
        assert_eq!(count_ge_1, 0);
    }

    /// `noise_like` with `Bernoulli(p)` matches the reference's shape and
    /// device and draws ones at rate `p`.
    #[test]
    #[serial]
    fn test_noise_like_bernoulli() {
        let device = cpu_device();

        let reference: Tensor<2> = Tensor::ones([100, 100], &device);

        let p = 0.1;

        let noise = NoiseOptions::default()
            .with_distribution(Distribution::Bernoulli(p))
            .noise_like(&reference);

        assert_eq!(noise.shape(), reference.shape());
        assert_eq!(noise.device(), reference.device());

        let numel = noise.shape().num_elements();
        let ratio = noise.clone().sum().into_scalar::<f64>() / numel as f64;
        assert_rate_close(ratio, p, numel, 6.0);
    }
}
