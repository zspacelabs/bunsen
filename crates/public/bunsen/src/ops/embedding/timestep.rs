//! Sinusoidal embeddings of a scalar.
use alloc::vec::Vec;

use burn::{
    Tensor,
    config::Config,
    prelude::TensorData,
    tensor::Device,
};
// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

/// Which half of a sinusoidal embedding holds the cosines.
#[derive(Config, Copy, Debug, PartialEq, Eq)]
pub enum SinusoidOrder {
    /// The cosines of every frequency, then their sines (`guided-diffusion`'s
    /// `timestep_embedding`, Voxtral Realtime's delay embedding).
    CosFirst,

    /// The sines of every frequency, then their cosines (`VoxCPM`'s
    /// `SinusoidalPosEmb`, as [`sinusoid_table`](super::sinusoid_table)).
    SinFirst,
}

/// What the frequency exponents of a sinusoidal embedding divide by, for
/// `half = channels / 2` frequencies.
#[derive(Config, Copy, Debug, PartialEq, Eq)]
pub enum SinusoidDivisor {
    /// `half`: the frequencies run from 1 down to
    /// `theta^(-(half - 1) / half)`, short of `1 / theta`.
    Half,

    /// `half - 1`: the frequencies run from 1 down to exactly `1 / theta`.
    HalfMinusOne,
}

impl SinusoidDivisor {
    /// The divisor for `half` frequencies.
    pub fn divisor(
        &self,
        half: usize,
    ) -> usize {
        match self {
            Self::Half => half,
            Self::HalfMinusOne => half.saturating_sub(1),
        }
    }
}

/// The sinusoidal embedding of one scalar, `t`: a cosine and a sine of `t`
/// at each of `channels / 2` frequencies.
///
/// With `half = channels / 2`, the scaled input `s = input_scale * t` and
/// the [`divisor`](Self::divisor) `d` (`half`, or `half - 1`), frequency `i`
/// is `f_i = exp(-i * ln(theta) / d)`; its cosine `cos(s * f_i)` sits at
/// column `i` and its sine `sin(s * f_i)` at column `half + i`, or the other
/// way round under [`SinusoidOrder::SinFirst`]. Computed in f32 (the scaled
/// input rounded to f32 once), as the references compute it.
///
/// The default is the timestep embedding of diffusion models
/// (`guided-diffusion`'s `timestep_embedding`) at `theta` 10000: cosines
/// first, over `half`, unscaled.
///
/// Unlike [`sinusoid_table`](super::sinusoid_table), which tabulates
/// integer positions, this embeds one scalar, which may be fractional.
///
/// ## Discussion
///
/// Voxtral Realtime conditions its decoder on the default at its delay in
/// tokens (`transformers`' `VoxtralRealtimeTimeEmbedding`). `VoxCPM`'s flow
/// estimator embeds its flow time `t` in `[0, 1]` sines first, over
/// `half - 1`, at an `input_scale` of 1000 (`SinusoidalPosEmb`).
#[derive(Config, Copy, Debug, PartialEq)]
pub struct TimestepEmbeddingConfig {
    /// The embedding width: a cosine and a sine per frequency, so even and
    /// positive (at least 4 over [`SinusoidDivisor::HalfMinusOne`]).
    pub channels: usize,

    /// The base of the frequencies: the lowest is `1 / theta` over
    /// [`SinusoidDivisor::HalfMinusOne`], just above it over
    /// [`SinusoidDivisor::Half`].
    #[config(default = 10_000.0)]
    pub theta: f64,

    /// Which half holds the cosines.
    #[config(default = "SinusoidOrder::CosFirst")]
    pub order: SinusoidOrder,

    /// What the frequency exponents divide by.
    #[config(default = "SinusoidDivisor::Half")]
    pub divisor: SinusoidDivisor,

    /// The factor `t` is multiplied by before it is embedded.
    #[config(default = 1.0)]
    pub input_scale: f64,
}

impl TimestepEmbeddingConfig {
    /// The embedding of `t`.
    ///
    /// # Returns
    /// `[channels]`.
    ///
    /// # Panics
    /// If `channels` is odd or 0, or 2 over [`SinusoidDivisor::HalfMinusOne`]
    /// (one frequency, and nothing to divide its exponent by).
    pub fn embed(
        &self,
        t: f32,
        device: &Device,
    ) -> Tensor<1> {
        let channels = self.channels;
        // A cosine and a sine per frequency.
        let [half] = crate::contracts::unpack_shape_contract!([2 * "half"], &[channels], &["half"]);
        let divisor = self.divisor.divisor(half);
        assert!(
            half > 0 && divisor > 0,
            "TimestepEmbeddingConfig::embed: channels ({channels}) must be even and positive, \
             and at least 4 over HalfMinusOne"
        );
        let theta = self.theta as f32;
        let s = (f64::from(t) * self.input_scale) as f32;
        let angles: Vec<f32> = (0..half)
            .map(|i| s * (-theta.ln() * i as f32 / divisor as f32).exp())
            .collect();
        let cosines = angles.iter().map(|a| a.cos());
        let sines = angles.iter().map(|a| a.sin());
        let data: Vec<f32> = match self.order {
            SinusoidOrder::CosFirst => cosines.chain(sines).collect(),
            SinusoidOrder::SinFirst => sines.chain(cosines).collect(),
        };
        Tensor::from_data(TensorData::new(data, [channels]), device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::testing::{
        assert_scalar_close,
        cpu_device,
        tensor_to_vec_as,
    };

    /// The defaults: cosines first, over `half`, unscaled, at `theta` 10000.
    #[test]
    fn test_timestep_embedding_config_defaults() {
        let config = TimestepEmbeddingConfig::new(8);
        assert_eq!(
            (
                config.theta,
                config.order,
                config.divisor,
                config.input_scale
            ),
            (
                10_000.0,
                SinusoidOrder::CosFirst,
                SinusoidDivisor::Half,
                1.0
            )
        );
        assert_eq!(SinusoidDivisor::Half.divisor(4), 4);
        assert_eq!(SinusoidDivisor::HalfMinusOne.divisor(4), 3);
    }

    /// The default puts the cosines first and the sines second, at
    /// frequencies `exp(-ln(theta) * i / half)`; at `t = 0` every cosine is 1
    /// and every sine 0.
    #[test]
    fn test_timestep_embedding_cos_first() {
        let e = TimestepEmbeddingConfig::new(8).embed(6.0, &cpu_device());
        let values: Vec<f32> = tensor_to_vec_as::<f32, _>(&e);
        let f: Vec<f64> = (0..4)
            .map(|i| (-(10_000f64).ln() * i as f64 / 4.0).exp())
            .collect();
        for i in 0..4 {
            assert_scalar_close(values[i] as f64, (6.0 * f[i]).cos(), 1e-6);
            assert_scalar_close(values[4 + i] as f64, (6.0 * f[i]).sin(), 1e-6);
        }
        // At t = 0 every cosine is 1 and every sine 0.
        let zero: Vec<f32> =
            tensor_to_vec_as::<f32, _>(&TimestepEmbeddingConfig::new(6).embed(0.0, &cpu_device()));
        assert_eq!(zero, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
    }

    /// Sines first, over `half - 1`, scaled: frequencies
    /// `theta^(-i / (half - 1))` from 1 down to `1 / theta`, at
    /// `input_scale * t`.
    #[test]
    fn test_timestep_embedding_sin_first_scaled() {
        let config = TimestepEmbeddingConfig::new(8)
            .with_theta(100.0)
            .with_order(SinusoidOrder::SinFirst)
            .with_divisor(SinusoidDivisor::HalfMinusOne)
            .with_input_scale(1000.0);
        let values: Vec<f32> = tensor_to_vec_as::<f32, _>(&config.embed(0.003, &cpu_device()));
        // Angles 3 * 100^(-i / 3): 3 down to 0.03.
        for i in 0..4 {
            let angle = 3.0 * 100f64.powf(-(i as f64) / 3.0);
            assert_scalar_close(values[i] as f64, angle.sin(), 1e-6);
            assert_scalar_close(values[4 + i] as f64, angle.cos(), 1e-6);
        }
        let zero: Vec<f32> = tensor_to_vec_as::<f32, _>(&config.embed(0.0, &cpu_device()));
        assert_eq!(zero, [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
    }

    /// The default is bit for bit the f32 formula Voxtral Realtime's delay
    /// condition is held to (cosines first, at `exp(-ln(theta) * i / half)`),
    /// over a grid of inputs, widths and bases.
    #[test]
    fn test_timestep_embedding_default_is_bit_identical() {
        fn reference(
            t: f32,
            channels: usize,
            theta: f32,
        ) -> Vec<f32> {
            let half = channels / 2;
            let angles: Vec<f32> = (0..half)
                .map(|i| t * (-theta.ln() * i as f32 / half as f32).exp())
                .collect();
            angles
                .iter()
                .map(|a| a.cos())
                .chain(angles.iter().map(|a| a.sin()))
                .collect()
        }

        let device = cpu_device();
        let ts: Vec<f32> = (0..=64)
            .map(|d| d as f32)
            .chain([0.5, 0.3, 1e-3, 127.75, 480.0, 1000.0, 12_345.0, 1e6])
            .collect();
        for theta in [10_000f32, 100.0, 1e6] {
            for channels in [2, 6, 12, 64, 3072] {
                let config = TimestepEmbeddingConfig::new(channels).with_theta(f64::from(theta));
                for &t in &ts {
                    let got: Vec<f32> = tensor_to_vec_as::<f32, _>(&config.embed(t, &device));
                    let expected = reference(t, channels, theta);
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(
                        bits(&got),
                        bits(&expected),
                        "t {t}, channels {channels}, theta {theta}"
                    );
                }
            }
        }
    }

    /// `VoxCPM`'s `SinusoidalPosEmb` as caramel.py's `FlowEstimator._sin_emb`
    /// computes it, from `testdata/voxcpm/timestep.safetensors`: the toy
    /// `LocDiT`'s width (24) at a 16-step schedule's times and 0.3, and the
    /// release's (1024) at 0, 0.3, 0.75 and 1; f32, before the release's bf16
    /// cast.
    #[cfg(feature = "store")]
    #[test]
    fn test_timestep_embedding_matches_voxcpm() {
        use crate::support::testing::{
            ToyFixture,
            testdata,
        };

        let device = cpu_device();
        let fixture = ToyFixture::load_io(testdata!("voxcpm/timestep.safetensors"), &device);
        for (ts, channels) in [("t", 24), ("t_wide", 1024)] {
            let config = TimestepEmbeddingConfig::new(channels)
                .with_order(SinusoidOrder::SinFirst)
                .with_divisor(SinusoidDivisor::HalfMinusOne)
                .with_input_scale(1000.0);
            let ts: Vec<f32> = tensor_to_vec_as::<f32, _>(&fixture.io::<1>(ts));
            let expected: Vec<f32> =
                tensor_to_vec_as::<f32, _>(&fixture.io::<2>(&format!("embedding.{channels}")));
            assert_eq!(expected.len(), ts.len() * channels);
            for (row, &t) in ts.iter().enumerate() {
                let got: Vec<f32> = tensor_to_vec_as::<f32, _>(&config.embed(t, &device));
                // Both sides' angles are f32, rounded apart: within a few
                // ulps of the top frequency's angle, `1000 t`.
                let tolerance = 1e-6 + 2.5e-7 * 1000.0 * f64::from(t);
                for (g, e) in got
                    .iter()
                    .zip(&expected[row * channels..(row + 1) * channels])
                {
                    assert_scalar_close(f64::from(*g), f64::from(*e), tolerance);
                }
            }
        }
    }
}
