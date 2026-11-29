//! Sinusoidal embeddings of a scalar.
use alloc::vec::Vec;

use burn::{
    Tensor,
    prelude::TensorData,
    tensor::Device,
};
// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

/// The sinusoidal embedding of one scalar, `t`: the cosines of `t` at every
/// frequency, then their sines.
///
/// Frequency `i`: `cos(t * f_i)` at column `i` and `sin(t * f_i)` at column
/// `channels / 2 + i`, with `f_i = exp(-i * ln(theta) / (channels / 2))`.
/// This is the timestep embedding of diffusion models (`guided-diffusion`'s
/// `timestep_embedding`), and the delay embedding Voxtral Realtime conditions
/// its decoder on (`transformers`' `VoxtralRealtimeTimeEmbedding`). Computed
/// in f32, as both compute it.
///
/// Unlike [`sinusoid_table`](super::sinusoid_table), which tabulates
/// positions, the cosines come first, and the frequencies divide by
/// `channels / 2`, not `channels / 2 - 1`.
///
/// # Returns
/// `[channels]`.
///
/// # Panics
/// If `channels` is odd or 0.
pub fn timestep_embedding(
    t: f32,
    channels: usize,
    theta: f32,
    device: &Device,
) -> Tensor<1> {
    // A cosine and a sine per frequency.
    let [half] = crate::contracts::unpack_shape_contract!([2 * "half"], &[channels], &["half"]);
    assert!(
        half > 0,
        "timestep_embedding: channels ({channels}) must be even and positive"
    );
    let angles: Vec<f32> = (0..half)
        .map(|i| t * (-theta.ln() * i as f32 / half as f32).exp())
        .collect();
    let data: Vec<f32> = angles
        .iter()
        .map(|a| a.cos())
        .chain(angles.iter().map(|a| a.sin()))
        .collect();
    Tensor::from_data(TensorData::new(data, [channels]), device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::testing::{
        assert_scalar_close,
        cpu_device,
        tensor_to_vec_as,
    };

    /// `timestep_embedding` puts the cosines first and the sines second, at
    /// frequencies `exp(-ln(base) * i / half)`; at `t = 0` every cosine is 1
    /// and every sine 0.
    #[test]
    fn test_timestep_embedding() {
        let e = timestep_embedding(6.0, 8, 10_000.0, &cpu_device());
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
            tensor_to_vec_as::<f32, _>(&timestep_embedding(0.0, 6, 10_000.0, &cpu_device()));
        assert_eq!(zero, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
    }
}
