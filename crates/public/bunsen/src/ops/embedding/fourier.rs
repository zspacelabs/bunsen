//! Fourier features of a 2-d grid's positions.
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

/// The Fourier features of each cell of a `[height, width]` grid, `XCiT`'s
/// `PositionalEncodingFourier` before its projection: `hidden` channels of
/// the row's position, then `hidden` of the column's.
///
/// A cell's row `r` (1-based) is normalised to `y = r / (height + 1e-6) · 2π`
/// (its column likewise, over the width); channel `j` of `y`'s `hidden` is
/// `sin(y / t_j)` for even `j` and `cos(y / t_j)` for odd `j`, with
/// `t_j = temperature^(2 ⌊j / 2⌋ / hidden)`. Computed in f32, as timm
/// computes it.
///
/// # Returns
///
/// `[1, 2 * hidden, height, width]`.
///
/// # Panics
///
/// If `hidden` is odd or 0.
pub fn fourier_grid_features(
    grid: [usize; 2],
    hidden: usize,
    temperature: f32,
    device: &Device,
) -> Tensor<4> {
    assert!(
        hidden > 0 && hidden.is_multiple_of(2),
        "fourier_grid_features: hidden ({hidden}) must be even and nonzero"
    );
    let [h, w] = grid;
    let scale = 2.0 * core::f32::consts::PI;
    let t: Vec<f32> = (0..hidden)
        .map(|j| temperature.powf((2 * (j / 2)) as f32 / hidden as f32))
        .collect();
    let channels = |pos: f32| {
        t.iter().enumerate().map(move |(j, t)| match j % 2 {
            0 => (pos / t).sin(),
            _ => (pos / t).cos(),
        })
    };
    let normalised = |i: usize, n: usize| (i + 1) as f32 / (n as f32 + 1e-6) * scale;
    // Channel-major: each channel's whole grid, row by row.
    let mut data = alloc::vec![0.0f32; 2 * hidden * h * w];
    for r in 0..h {
        for c in 0..w {
            let cell = r * w + c;
            let rows = channels(normalised(r, h));
            let cols = channels(normalised(c, w));
            for (k, v) in rows.chain(cols).enumerate() {
                data[k * h * w + cell] = v;
            }
        }
    }
    Tensor::from_data(TensorData::new(data, [1, 2 * hidden, h, w]), device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::testing::{
        assert_scalar_close,
        cpu_device,
        tensor_to_vec_as,
    };

    /// The row's channels come first, then the column's; each pair is a
    /// sine and a cosine of one frequency.
    #[test]
    fn test_fourier_grid_features() {
        let device = cpu_device();
        let features = fourier_grid_features([2, 3], 4, 100.0, &device);
        assert_eq!(features.dims(), [1, 8, 2, 3]);
        let values: Vec<f32> = tensor_to_vec_as(&features);
        let at = |k: usize, r: usize, c: usize| values[k * 6 + r * 3 + c];
        let tau = 2.0 * core::f64::consts::PI;
        // The cell at row 1, column 2: y = 2 / 2 · 2π, x = 3 / 3 · 2π.
        let (y, x) = (2.0 / (2.0 + 1e-6) * tau, 3.0 / (3.0 + 1e-6) * tau);
        let expected = [
            y.sin(),
            y.cos(),
            (y / 10.0).sin(),
            (y / 10.0).cos(),
            x.sin(),
            x.cos(),
            (x / 10.0).sin(),
            (x / 10.0).cos(),
        ];
        for (k, e) in expected.into_iter().enumerate() {
            assert_scalar_close(f64::from(at(k, 1, 2)), e, 1e-5);
        }
    }
}
