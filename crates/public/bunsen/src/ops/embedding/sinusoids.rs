//! Sinusoidal position tables.
use alloc::vec::Vec;

use burn::{
    Tensor,
    prelude::TensorData,
    tensor::{
        Device,
        TensorCreationOptions,
    },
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

/// The Transformer's sinusoidal position table: `length` rows of
/// `channels`, each frequency's sine and cosine side by side.
///
/// Position `p`, frequency `i`: `sin(p * f_i)` at column `2i` and
/// `cos(p * f_i)` at column `2i + 1`, with
/// `f_i = exp(2i * -ln(max_timescale) / channels)`. Computed in f64 and built
/// in `options`' dtype ([`interleaved_sinusoid_data`]'s values).
///
/// Unlike [`sinusoid_table`], the sines and cosines interleave, and the
/// frequencies divide by `channels`, not `channels / 2 - 1`.
///
/// # Returns
/// `[length, channels]`.
///
/// # Panics
/// If `channels` is odd or 0.
///
/// ## Discussion
///
/// This is the absolute position encoding of Vaswani et al. (2017), as
/// `PositionalEncoding` modules commonly tabulate it (`max_timescale`
/// 10000); burn's [`generate_sinusoids`](burn::nn::generate_sinusoids) is
/// the same table, computed in f32.
pub fn interleaved_sinusoid_table(
    length: usize,
    channels: usize,
    max_timescale: f64,
    options: impl Into<TensorCreationOptions>,
) -> Tensor<2> {
    Tensor::from_data(
        interleaved_sinusoid_data(length, channels, max_timescale),
        options,
    )
}

/// [`interleaved_sinusoid_table`]'s values on the host: `[length,
/// channels]` f64 data, for a check against a stored table without a
/// device.
///
/// # Panics
/// If `channels` is odd or 0.
pub fn interleaved_sinusoid_data(
    length: usize,
    channels: usize,
    max_timescale: f64,
) -> TensorData {
    // A sine and a cosine per frequency.
    let [half] = crate::contracts::unpack_shape_contract!([2 * "half"], &[channels], &["half"]);
    assert!(
        half > 0,
        "interleaved_sinusoid_data: channels ({channels}) must be even and positive"
    );
    let increment = -max_timescale.ln() / channels as f64;
    let inv: Vec<f64> = (0..half)
        .map(|i| ((2 * i) as f64 * increment).exp())
        .collect();
    let mut data = Vec::with_capacity(length * channels);
    for p in 0..length {
        for f in &inv {
            let angle = p as f64 * f;
            data.push(angle.sin());
            data.push(angle.cos());
        }
    }
    TensorData::new(data, [length, channels])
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

    /// `interleaved_sinusoid_table` puts each frequency's sine and cosine side
    /// by side, at frequencies `base^(-2i / channels)`; it is built in the
    /// options' dtype, from f64 values.
    #[test]
    fn test_interleaved_sinusoid_table() {
        use burn::tensor::DType;

        let device = cpu_device();
        let table = interleaved_sinusoid_table(3, 6, 10000.0, (&device, DType::F32));
        assert_eq!((table.dims(), table.dtype()), ([3, 6], DType::F32));
        let v: Vec<f32> = tensor_to_vec_as::<f32, _>(&table);
        // Position 0: sines 0, cosines 1.
        assert_eq!(&v[..6], &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
        // Position 2 at frequencies 1, 10000^(-1/3), 10000^(-2/3).
        for (i, f) in [1.0f64, 10000f64.powf(-1.0 / 3.0), 10000f64.powf(-2.0 / 3.0)]
            .into_iter()
            .enumerate()
        {
            assert_scalar_close(v[12 + 2 * i] as f64, (2.0 * f).sin(), 1e-6);
            assert_scalar_close(v[13 + 2 * i] as f64, (2.0 * f).cos(), 1e-6);
        }
        if device.supports_dtype(DType::F64) {
            let wide = interleaved_sinusoid_table(3, 6, 10000.0, (&device, DType::F64));
            assert_eq!(wide.dtype(), DType::F64);
            let w: Vec<f64> = tensor_to_vec_as::<f64, _>(&wide);
            assert_eq!(w[13], (2.0 * 1.0f64).cos());
            assert_scalar_close(w[17], (2.0 * 10000f64.powf(-2.0 / 3.0)).cos(), 1e-15);
        }
    }
}
