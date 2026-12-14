//! The FFT backend extension, and its autodiff.

use alloc::vec::Vec;

#[cfg(feature = "fusion")]
use burn::backend::Shape;
use burn::backend::{
    Autodiff,
    Backend,
    Slice,
    TensorData,
    TensorMetadata,
    autodiff::{
        checkpoint::{
            base::Checkpointer,
            strategy::CheckpointStrategy,
        },
        grads::Gradients,
        ops::{
            Backward,
            Ops,
            OpsKind,
        },
    },
    backend_extension,
    tensor::FloatTensor,
};

use super::{
    is_edge_bin,
    rfft_bins,
    split_complex,
};

/// The real FFTs of [`rfft_rows`](super::rfft_rows) and
/// [`irfft_rows`](super::irfft_rows), as a burn backend extension.
///
/// Implemented for burn's cube backends by bunsen's kernels, and for
/// `Autodiff` over them. Call the free functions: they fall back on devices
/// this trait has no implementation for. Every implementation checks the
/// shapes as they do, under fusion when the op is registered.
#[backend_extension(Cube, Autodiff, Fusion: cfg(feature = "fusion"))]
pub trait FftOps: Backend {
    /// `[2, rows, n_fft/2 + 1]`: the real and imaginary one-sided spectra of a
    /// `[rows, len]` signal, `len <= n_fft`, zero-padded to `n_fft`.
    ///
    /// # Panics
    ///
    /// If `signal` is not `[rows, len]`, `n_fft` is zero, or `len > n_fft`.
    #[fusion(dtype = signal, shape = rfft_shape(signal, n_fft))]
    fn fft_rfft(
        signal: FloatTensor<Self>,
        n_fft: usize,
    ) -> FloatTensor<Self>;

    /// `[rows, n_fft]`: the signal of `[rows, n_fft/2 + 1]` one-sided spectra.
    ///
    /// # Panics
    ///
    /// If `n_fft` is zero, or the spectra are not `[rows, n_fft/2 + 1]` alike.
    #[fusion(dtype = real, shape = irfft_shape(real, imag, n_fft))]
    fn fft_irfft(
        real: FloatTensor<Self>,
        imag: FloatTensor<Self>,
        n_fft: usize,
    ) -> FloatTensor<Self>;
}

/// [`FftOps::fft_rfft`]'s output shape under fusion, which calls this when
/// the op is registered, before it runs: the shapes are checked here, where a
/// wrong one is named at the call.
#[cfg(feature = "fusion")]
fn rfft_shape(
    signal: &Shape,
    n_fft: &usize,
) -> Shape {
    let [rows, _] = super::rfft_args(signal, *n_fft);
    Shape::new([2, rows, rfft_bins(*n_fft)])
}

/// [`FftOps::fft_irfft`]'s output shape under fusion, checking the spectra as
/// [`rfft_shape`] checks the signal.
#[cfg(feature = "fusion")]
fn irfft_shape(
    real: &Shape,
    imag: &Shape,
    n_fft: &usize,
) -> Shape {
    let rows = super::irfft_args(real, imag, *n_fft);
    Shape::new([rows, *n_fft])
}

/// `[1, 1, bins]` per-bin factors, to broadcast over a `[2, rows, bins]`
/// spectrum: `edge` at DC (and at Nyquist when `n_fft` is even), `interior`
/// elsewhere.
fn bin_weights<B: Backend>(
    n_fft: usize,
    edge: f64,
    interior: f64,
    like: &FloatTensor<B>,
) -> FloatTensor<B> {
    let bins = rfft_bins(n_fft);
    let values: Vec<f64> = (0..bins)
        .map(|k| match is_edge_bin(k, n_fft) {
            true => edge,
            false => interior,
        })
        .collect();
    B::float_from_data(
        TensorData::new(values, [1, 1, bins]).convert_dtype(like.dtype()),
        &like.device(),
    )
}

/// The forward runs the inner backend's transform; each backward is the other
/// transform, weighted per bin.
impl<B: FftOps, C: CheckpointStrategy> FftOps for Autodiff<B, C> {
    fn fft_rfft(
        signal: FloatTensor<Self>,
        n_fft: usize,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Rfft;

        impl<B: FftOps> Backward<B, 1> for Rfft {
            /// `(n_fft, len)`.
            type State = (usize, usize);

            fn backward(
                self,
                ops: Ops<Self::State, 1>,
                grads: &mut Gradients,
                _checkpointer: &mut Checkpointer,
            ) {
                let (n_fft, len) = ops.state;
                let [node] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let Some(node) = node else {
                    return;
                };
                // dx[n] = Σ_k Re(G[k]·e^(2πikn/n_fft)) = irfft(G·w)[n], w
                // undoing irfft's 1/n_fft, and halving the bins it counts
                // twice.
                let n = n_fft as f64;
                let weights = bin_weights::<B>(n_fft, n, 0.5 * n, &grad);
                let (real, imag) = split_complex::<B>(B::float_mul(grad, weights));
                let signal = B::fft_irfft(real, imag, n_fft);
                let signal = match len == n_fft {
                    true => signal,
                    false => {
                        let rows = signal.shape()[0];
                        B::float_slice(signal, &[Slice::from(0..rows), Slice::from(0..len)])
                    }
                };
                grads.register::<B>(node.id, signal);
            }
        }

        let len = signal.shape()[1];
        let guard = signal.node();
        let spectrum = B::fft_rfft(signal.into_primitive(), n_fft);
        match Rfft.prepare::<C>([guard]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish((n_fft, len), spectrum),
            OpsKind::UnTracked(prep) => prep.finish(spectrum),
        }
    }

    fn fft_irfft(
        real: FloatTensor<Self>,
        imag: FloatTensor<Self>,
        n_fft: usize,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Irfft;

        impl<B: FftOps> Backward<B, 2> for Irfft {
            /// `n_fft`.
            type State = usize;

            fn backward(
                self,
                ops: Ops<Self::State, 2>,
                grads: &mut Gradients,
                _checkpointer: &mut Checkpointer,
            ) {
                let n_fft = ops.state;
                let [node_real, node_imag] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                // dRe X[k] = w_k/n_fft·Re(rfft(g))[k], dIm X[k] =
                // w_k/n_fft·Im(rfft(g))[k], w_k = 2 for the bins irfft counts
                // twice.
                let spectrum = B::fft_rfft(grad, n_fft);
                let scale = 1.0 / n_fft as f64;
                let weights = bin_weights::<B>(n_fft, scale, 2.0 * scale, &spectrum);
                let (real, imag) = split_complex::<B>(B::float_mul(spectrum, weights));
                if let Some(node) = node_real {
                    grads.register::<B>(node.id, real);
                }
                if let Some(node) = node_imag {
                    grads.register::<B>(node.id, imag);
                }
            }
        }

        let guards = [real.node(), imag.node()];
        let signal = B::fft_irfft(real.into_primitive(), imag.into_primitive(), n_fft);
        match Irfft.prepare::<C>(guards).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish(n_fft, signal),
            OpsKind::UnTracked(prep) => prep.finish(signal),
        }
    }
}
