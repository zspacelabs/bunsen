//! The FFTs as DFTs by matmul, on any backend, and the host tables they use.
//!
//! [`rfft_rows`](super::rfft_rows) and [`irfft_rows`](super::irfft_rows) take
//! this path on devices without the FFT kernels. It is public for callers that
//! want it by name: on a backend outside the extension, as a reference for the
//! kernels, or for the tables alone, to fold a window or a weighting into
//! before the matmul.

use alloc::{
    vec,
    vec::Vec,
};

use burn::backend::{
    Backend,
    Shape,
    TensorData,
    TensorMetadata,
    tensor::FloatTensor,
};
// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

use super::{
    irfft_args,
    is_edge_bin,
    rfft_args,
    rfft_bins,
};

/// The angle `2π·(n·k mod n_fft)/n_fft` of `e^(-2πi·nk/n_fft)`, reduced before
/// scaling so it keeps its low bits at large `n·k`.
fn angle(
    n: usize,
    k: usize,
    n_fft: usize,
) -> f64 {
    core::f64::consts::TAU * ((n * k) % n_fft) as f64 / n_fft as f64
}

/// The `[len, n_fft/2 + 1]` forward real-DFT tables, row-major: the cosines,
/// and the sines with the forward transform's negative sign. A `[rows, len]`
/// signal times each is its spectrum's real and imaginary part, zero-padded to
/// `n_fft`.
pub fn rfft_tables(
    len: usize,
    n_fft: usize,
) -> (Vec<f64>, Vec<f64>) {
    (0..len)
        .flat_map(|n| (0..rfft_bins(n_fft)).map(move |k| angle(n, k, n_fft)))
        .map(|theta| {
            let (sin, cos) = theta.sin_cos();
            (cos, -sin)
        })
        .unzip()
}

/// The `[n_fft/2 + 1, n_fft]` inverse real-DFT tables, row-major, bin weights
/// and `1/n_fft` folded in: the cosines, and the negated sines. One-sided
/// spectra times each, summed, are their signal. Each bin but DC and an even
/// transform's Nyquist stands for itself and its mirror, so it counts twice.
pub fn irfft_tables(n_fft: usize) -> (Vec<f64>, Vec<f64>) {
    (0..rfft_bins(n_fft))
        .flat_map(|k| {
            let scale = match is_edge_bin(k, n_fft) {
                true => 1.0,
                false => 2.0,
            } / n_fft as f64;
            (0..n_fft).map(move |n| (scale, angle(n, k, n_fft)))
        })
        .map(|(scale, theta)| {
            let (sin, cos) = theta.sin_cos();
            (scale * cos, -scale * sin)
        })
        .unzip()
}

/// A host table as a tensor of `like`'s dtype, on its device.
fn table<B: Backend>(
    values: Vec<f64>,
    shape: [usize; 2],
    like: &FloatTensor<B>,
) -> FloatTensor<B> {
    B::float_from_data(
        TensorData::new(values, shape).convert_dtype(like.dtype()),
        &like.device(),
    )
}

/// `[2, rows, bins]`: the real and imaginary spectra of a `[rows, len]` signal
/// zero-padded to `n_fft`, as two matmuls against [`rfft_tables`].
///
/// [`split_complex`](super::split_complex) takes the result apart.
///
/// # Panics
///
/// If `signal` is not `[rows, len]`, `n_fft` is zero, or `len > n_fft`.
pub fn rfft<B: Backend>(
    signal: FloatTensor<B>,
    n_fft: usize,
) -> FloatTensor<B> {
    let [rows, len] = rfft_args(&signal.shape(), n_fft);
    let bins = rfft_bins(n_fft);
    let (cos, sin) = rfft_tables(len, n_fft);
    let (cos, sin) = (
        table::<B>(cos, [len, bins], &signal),
        table::<B>(sin, [len, bins], &signal),
    );
    let part = |table| {
        B::float_reshape(
            B::float_matmul(signal.clone(), table),
            Shape::new([1, rows, bins]),
        )
    };
    B::float_cat(vec![part(cos), part(sin)], 0)
}

/// `[rows, n_fft]`: the signal of `[rows, bins]` one-sided spectra, as two
/// matmuls against [`irfft_tables`].
///
/// # Panics
///
/// If `n_fft` is zero, or the spectra are not `[rows, n_fft/2 + 1]` alike.
pub fn irfft<B: Backend>(
    real: FloatTensor<B>,
    imag: FloatTensor<B>,
    n_fft: usize,
) -> FloatTensor<B> {
    irfft_args(&real.shape(), &imag.shape(), n_fft);
    let shape = [rfft_bins(n_fft), n_fft];
    let (cos, sin) = irfft_tables(n_fft);
    let (cos, sin) = (table::<B>(cos, shape, &real), table::<B>(sin, shape, &real));
    B::float_add(B::float_matmul(real, cos), B::float_matmul(imag, sin))
}
