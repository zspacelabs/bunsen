//! The FFTs' `CubeCL` kernels: one cube per row, in `f32` shared memory.
//!
//! [`rfft_rows`](super::rfft_rows) and [`irfft_rows`](super::irfft_rows)
//! launch [`rfft_kernel`](fn@rfft_kernel) and
//! [`irfft_kernel`](fn@irfft_kernel) on burn's cube backends where
//! [`fft_kernels_run`](super::fft_kernels_run) says they run. They are public
//! for a caller that launches them itself, or builds a kernel of its own on
//! [`stockham`](fn@stockham).
//!
//! A launch takes one cube per row, and `threads` units to a cube: the same
//! `threads` as the kernel's comptime argument. The extension takes
//! `n_fft / 2`, clamped to the device's units per cube and to 256. The tensors
//! are contiguous and row-major. Each cube holds four `f32` buffers of `n_fft`
//! points in shared memory, [`kernel_shared_bytes`], which must fit the
//! device.

// `#[cube]` generates public items beside each kernel (its expansion module,
// launch functions and argument types), which take no docs. Every item written
// here has its own.
#![allow(missing_docs)]

use cubecl::prelude::*;

/// The shared memory, in bytes, a cube of [`rfft_kernel`](fn@rfft_kernel) or
/// [`irfft_kernel`](fn@irfft_kernel) takes for an `n_fft`-point transform:
/// four `f32` buffers of `n_fft` points, whatever the tensors' dtype.
pub fn kernel_shared_bytes(n_fft: usize) -> usize {
    4 * n_fft * size_of::<f32>()
}

/// A mixed-radix Stockham FFT of the `n` points in `a`, in place, through `b`.
/// Each stage takes the smallest prime left in `n` as its radix and evaluates
/// its butterflies directly, so any `n` works; one with only small factors
/// takes few stages. A stage reads `a`, writes `b`, and copies `b` back.
///
/// `sign` is the exponent's: `-1` forward, `1` inverse (unnormalized). It runs
/// in `f32` whatever the tensors' dtype: a twiddle angle in `f16` would lose
/// its index's low bits past 2048 points, and in `bf16` past 256.
// `is_multiple_of` is not a kernel operation.
#[allow(clippy::manual_is_multiple_of)]
#[cube]
pub fn stockham(
    a_re: &mut Shared<[f32]>,
    a_im: &mut Shared<[f32]>,
    b_re: &mut Shared<[f32]>,
    b_im: &mut Shared<[f32]>,
    #[comptime] n: usize,
    #[comptime] threads: usize,
    sign: f32,
) {
    let tau = core::f32::consts::TAU;
    // The product of the radices done so far.
    let mut done = 1usize;
    // A runtime variable: one initialized from a comptime value is a
    // constant, and cannot be stored to.
    let mut rest = 0usize;
    rest += comptime![n];
    while rest > 1 {
        let mut radix = 2usize;
        while rest % radix != 0 {
            radix += 1;
        }
        let groups = comptime![n] / radix;
        let span = done * radix;

        let mut j = UNIT_POS as usize;
        while j < groups {
            let jm = j % done;
            let base = (j / done) * span + jm;
            let mut k = 0usize;
            while k < radix {
                let mut acc_re = 0.0_f32;
                let mut acc_im = 0.0_f32;
                let mut q = 0usize;
                while q < radix {
                    let idx = j + q * groups;
                    let x_re = a_re[idx];
                    let x_im = a_im[idx];
                    // The twiddle and the butterfly's own root in one angle,
                    // its index reduced before scaling.
                    let t = (q * (jm + k * done)) % span;
                    let theta = sign * tau * f32::cast_from(t) / f32::cast_from(span);
                    let c = theta.cos();
                    let s = theta.sin();
                    acc_re += x_re * c - x_im * s;
                    acc_im += x_re * s + x_im * c;
                    q += 1;
                }
                let out = base + k * done;
                b_re[out] = acc_re;
                b_im[out] = acc_im;
                k += 1;
            }
            j += comptime![threads];
        }
        sync_cube();

        let mut i = UNIT_POS as usize;
        while i < comptime![n] {
            a_re[i] = b_re[i];
            a_im[i] = b_im[i];
            i += comptime![threads];
        }
        sync_cube();

        done = span;
        rest /= radix;
    }
}

/// `[rows, len]` real rows, zero-padded to `n_fft`, to the
/// `[2, rows, n_fft/2 + 1]` real and imaginary one-sided spectra, computed in
/// `f32`.
#[cube(launch)]
pub fn rfft_kernel<F: Float>(
    signal: &Tensor<F>,
    spectrum: &mut Tensor<F>,
    rows: u32,
    len: u32,
    #[comptime] n_fft: usize,
    #[comptime] threads: usize,
    #[define(F)] _dtype: ElemType,
) {
    let row = CUBE_POS;
    if row >= rows as usize {
        terminate!();
    }
    let len = len as usize;
    let mut a_re = Shared::<[f32]>::new_slice(n_fft);
    let mut a_im = Shared::<[f32]>::new_slice(n_fft);
    let mut b_re = Shared::<[f32]>::new_slice(n_fft);
    let mut b_im = Shared::<[f32]>::new_slice(n_fft);

    let mut i = UNIT_POS as usize;
    while i < n_fft {
        let mut x = 0.0_f32;
        if i < len {
            x = f32::cast_from(signal[row * len + i]);
        }
        a_re[i] = x;
        a_im[i] = 0.0_f32;
        i += threads;
    }
    sync_cube();

    stockham(
        &mut a_re, &mut a_im, &mut b_re, &mut b_im, n_fft, threads, -1.0_f32,
    );

    let bins = comptime![n_fft / 2 + 1];
    let rows = rows as usize;
    let mut k = UNIT_POS as usize;
    while k < bins {
        spectrum[row * bins + k] = F::cast_from(a_re[k]);
        spectrum[(rows + row) * bins + k] = F::cast_from(a_im[k]);
        k += threads;
    }
}

/// `[rows, n_fft/2 + 1]` real and imaginary one-sided spectra to the
/// `[rows, n_fft]` real signal, divided by `n_fft`, computed in `f32`.
#[cube(launch)]
pub fn irfft_kernel<F: Float>(
    real: &Tensor<F>,
    imag: &Tensor<F>,
    signal: &mut Tensor<F>,
    rows: u32,
    #[comptime] n_fft: usize,
    #[comptime] threads: usize,
    #[define(F)] _dtype: ElemType,
) {
    let row = CUBE_POS;
    if row >= rows as usize {
        terminate!();
    }
    let bins = comptime![n_fft / 2 + 1];
    let mut a_re = Shared::<[f32]>::new_slice(n_fft);
    let mut a_im = Shared::<[f32]>::new_slice(n_fft);
    let mut b_re = Shared::<[f32]>::new_slice(n_fft);
    let mut b_im = Shared::<[f32]>::new_slice(n_fft);

    // The full spectrum by Hermitian symmetry, X[k] = conj(X[n_fft - k]). The
    // DC and Nyquist imaginary parts only reach the imaginary output, which is
    // dropped.
    let mut i = UNIT_POS as usize;
    while i < n_fft {
        let mirrored = i >= bins;
        let k = select(mirrored, n_fft - i, i);
        let im = f32::cast_from(imag[row * bins + k]);
        a_re[i] = f32::cast_from(real[row * bins + k]);
        a_im[i] = select(mirrored, -im, im);
        i += threads;
    }
    sync_cube();

    stockham(
        &mut a_re, &mut a_im, &mut b_re, &mut b_im, n_fft, threads, 1.0_f32,
    );

    let scale = 1.0_f32 / f32::cast_from(n_fft);
    let mut t = UNIT_POS as usize;
    while t < n_fft {
        signal[row * n_fft + t] = F::cast_from(a_re[t] * scale);
        t += threads;
    }
}
