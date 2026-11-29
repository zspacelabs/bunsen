//! Sinusoidal position tables.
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

/// The sinusoidal position table of Whisper's audio encoder and its
/// descendants (Qwen3-ASR's): `length` rows of `channels`, the sines of every
/// frequency followed by their cosines.
///
/// Position `p`, frequency `i`: `sin(p * f_i)` at column `i` and
/// `cos(p * f_i)` at column `channels / 2 + i`, with
/// `f_i = exp(-i * ln(max_timescale) / (channels / 2 - 1))`. Computed in f32,
/// as `openai-whisper`'s `sinusoids` and `transformers`'
/// `SinusoidsPositionEmbedding` compute it.
///
/// # Returns
/// `[length, channels]`.
///
/// # Panics
/// If `channels` is odd or less than 4.
pub fn sinusoid_table(
    length: usize,
    channels: usize,
    max_timescale: f32,
    device: &Device,
) -> Tensor<2> {
    // A sine and a cosine per frequency.
    let [half] = crate::contracts::unpack_shape_contract!([2 * "half"], &[channels], &["half"]);
    assert!(
        half >= 2,
        "sinusoid_table: channels ({channels}) must be even and at least 4"
    );
    let increment = max_timescale.ln() / (half - 1) as f32;
    let inv: Vec<f32> = (0..half).map(|i| (-increment * i as f32).exp()).collect();
    let mut data = Vec::with_capacity(length * channels);
    for p in 0..length {
        let row: Vec<f32> = inv.iter().map(|f| p as f32 * f).collect();
        data.extend(row.iter().map(|a| a.sin()));
        data.extend(row.iter().map(|a| a.cos()));
    }
    Tensor::from_data(TensorData::new(data, [length, channels]), device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::testing::{
        assert_scalar_close,
        cpu_device,
        tensor_to_vec_as,
    };

    /// `sinusoid_table` puts the sines first and the cosines second, at
    /// frequencies `base^(-i / (half - 1))` from 1 down to `1 / base`.
    #[test]
    fn test_sinusoid_table() {
        let table = sinusoid_table(3, 6, 10000.0, &cpu_device());
        assert_eq!(table.dims(), [3, 6]);
        let v: Vec<f32> = tensor_to_vec_as::<f32, _>(&table);
        // Position 0: sines 0, cosines 1.
        assert_eq!(&v[..6], &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        // Frequencies 1, 10000^(-1/2), 10000^-1.
        let expected = [1f32.sin(), 0.01f32.sin(), 0.0001f32.sin()];
        for (a, b) in v[6..9].iter().zip(expected) {
            assert_scalar_close(*a, b, 1e-6);
        }
    }
}
